# Copyright 2022 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NeRF and its MLPs, with helper functions for construction and rendering."""

import functools
from typing import Any, Callable, List, Mapping, MutableMapping, Optional, Text, Tuple

import numpy as np
from flax import linen as nn
import gin
from internal import configs, shadow
from internal import coord
from internal import geopoly
from internal import image
from internal import math
from internal import ref_utils
from internal import render
from internal import stepfun
from internal import utils
import jax
from jax import random
import jax.numpy as jnp
from dataclasses import asdict

from internal.NormalUtils import getLight,getLight3D
from shadowmap import getVisibility


gin.config.external_configurable(math.safe_exp, module='math')
gin.config.external_configurable(coord.contract, module='coord')


def random_split(rng):
  if rng is None:
    key = None
  else:
    key, rng = random.split(rng)
  return key, rng


@gin.configurable
class Model(nn.Module):
  """A mip-Nerf360 model containing all MLPs."""
  config: Any = None  # A Config class, must be set upon construction.
  num_prop_samples: int = 64  # The number of samples for each proposal level.
  num_nerf_samples: int = 32  # The number of samples the final nerf level.
  num_levels: int = 3  # The number of sampling levels (3==2 proposals, 1 nerf).
  bg_intensity_range: Tuple[float] = (1., 1.)  # The range of background colors.
  anneal_slope: float = 10  # Higher = more rapid annealing.
  stop_level_grad: bool = True  # If True, don't backprop across levels.
  use_viewdirs: bool = True  # If True, use view directions as input.
  raydist_fn: Callable[..., Any] = None  # The curve used for ray dists.
  ray_shape: str = 'cone'  # The shape of cast rays ('cone' or 'cylinder').
  disable_integration: bool = False  # If True, use PE instead of IPE.
  single_jitter: bool = True  # If True, jitter whole rays instead of samples.
  dilation_multiplier: float = 0.5  # How much to dilate intervals relatively.
  dilation_bias: float = 0.0025  # How much to dilate intervals absolutely.
  num_glo_features: int = 0  # GLO vector length, disabled if 0.
  num_glo_embeddings: int = 1000  # Upper bound on max number of train images.
  learned_exposure_scaling: bool = False  # Learned exposure scaling (RawNeRF).
  near_anneal_rate: Optional[float] = None  # How fast to anneal in near bound.
  near_anneal_init: float = 0.95  # Where to initialize near bound (in [0, 1]).
  single_mlp: bool = False  # Use the NerfMLP for all rounds of sampling.
  resample_padding: float = 0.0  # Dirichlet/alpha "padding" on the histogram.
  use_gpu_resampling: bool = False  # Use gather ops for faster GPU resampling.
  opaque_background: bool = False  # If true, make the background opaque.
  merge:bool=False
  propMLPConfig: Any = None
  nerfMLPConfig: Any = None
  merge_propMLPConfig: Any = None
  merge_nerfMLPConfig: Any = None
  merge_ModelConfig: Any = None
  merge_Config: Any = None
  nerf_config:Any = None

  @nn.compact
  def __call__(
      self,
      rng,
      rays,
      train_frac,
      compute_extras,
      zero_glo=True,
      lightInfo={
          # 'pose': jnp.concatenate([jnp.eye(3),jnp.zeros((3,1))],axis=-1),
          "id":'000',
          'camtoworlds':jnp.concatenate([jnp.eye(3),jnp.zeros((3,1))],axis=-1),
          'K': jnp.eye(3),
          'H':1000,
          "W": 1000,
          "focal":1000
      },
      angle=None,
      normal_light=None,
      average_reflectance_level=0.6,
      ViewInfo=jnp.concatenate([jnp.eye(3),jnp.zeros((3,1))],axis=-1),
  ):
    """The mip-NeRF Model.

    Args:
      rng: random number generator (or None for deterministic output).
      rays: util.Rays, a pytree of ray origins, directions, and viewdirs.
      train_frac: float in [0, 1], what fraction of training is complete.
      compute_extras: bool, if True, compute extra quantities besides color.
      zero_glo: bool, if True, when using GLO pass in vector of zeros.

    Returns:
      ret: list, [*(rgb, distance, acc)]
    """

    # Construct MLPs. WARNING: Construction order may matter, if MLP weights are
    # being regularized.
    nerf_mlp = NerfMLP(**asdict(self.nerfMLPConfig),color_shading=self.config.use_color_shading,use_viewDirections=self.config.use_viewDirections,intrinsicDecompose=self.config.intrinsicDecompose,only_shadingView=self.config.only_shadingView)
    prop_mlp = self.nerf_mlp if self.single_mlp else PropMLP(**asdict(self.propMLPConfig),color_shading=self.config.use_color_shading,use_viewDirections=self.config.use_viewDirections,intrinsicDecompose=self.config.intrinsicDecompose,only_shadingView=self.config.only_shadingView)
    if self.config.use_nerfnormal:
        # nerf_nerf_mlp = self.param()
        # nerf_prop_mlp = self.param('nerf_prop_mlp', )
        nerf_nerf_mlp = NerfMLP(**asdict(self.nerf_config['nerfMLPConfig']),
                                color_shading=self.nerf_config['config'].use_color_shading,
                                use_viewDirections=self.nerf_config['config'].use_viewDirections,
                                intrinsicDecompose=self.nerf_config['config'].intrinsicDecompose)
        nerf_prop_mlp = self.nerf_mlp if self.single_mlp else self.nerf_mlp if self.single_mlp else PropMLP(
            **asdict(self.nerf_config['propMLPConfig']),
            color_shading=self.nerf_config['config'].use_color_shading,
            use_viewDirections=self.nerf_config['config'].use_viewDirections,
            intrinsicDecompose=self.nerf_config['config'].intrinsicDecompose)


    if self.num_glo_features > 0:
      if not zero_glo:
        # Construct/grab GLO vectors for the cameras of each input ray.
        glo_vecs = nn.Embed(self.num_glo_embeddings, self.num_glo_features)
        cam_idx = rays.cam_idx[..., 0]
        glo_vec = glo_vecs(cam_idx)
      else:
        glo_vec = jnp.zeros(rays.origins.shape[:-1] + (self.num_glo_features,))
    else:
      glo_vec = None

    if self.learned_exposure_scaling:
      # Setup learned scaling factors for output colors.
      max_num_exposures = self.num_glo_embeddings
      # Initialize the learned scaling offsets at 0.
      init_fn = jax.nn.initializers.zeros
      exposure_scaling_offsets = nn.Embed(
          max_num_exposures,
          features=3,
          embedding_init=init_fn,
          name='exposure_scaling_offsets')

    # Define the mapping from normalized to metric ray distance.
    t_to_s, s_to_t = coord.construct_ray_warps(self.raydist_fn, rays.near, rays.far)

    # Initialize the range of (normalized) distances for each ray to [0, 1],
    # and assign that single interval a weight of 1. These distances and weights
    # will be repeatedly updated as we proceed through sampling levels.
    # `near_anneal_rate` can be used to anneal in the near bound at the start
    # of training, eg. 0.1 anneals in the bound over the first 10% of training.
    if self.near_anneal_rate is None:
      init_s_near = 0.
    else:
      init_s_near = jnp.clip(1 - train_frac / self.near_anneal_rate, 0,
                             self.near_anneal_init)
    init_s_far = 1.
    sdist = jnp.concatenate([
        jnp.full_like(rays.near, init_s_near),
        jnp.full_like(rays.far, init_s_far)
    ],
                            axis=-1)
    weights = jnp.ones_like(rays.near)
    prod_num_samples = 1

    if self.merge:
        #TODO:2，6
        nerf_mlp1 = NerfMLP(**asdict(self.merge_nerfMLPConfig),color_shading=self.merge_Config.use_color_shading,use_viewDirections=self.merge_Config.use_viewDirections,intrinsicDecompose=self.merge_Config.intrinsicDecompose,only_shadingView=self.merge_Config.only_shadingView)
        prop_mlp1 = nerf_mlp1 if self.single_mlp else PropMLP(**asdict(self.merge_propMLPConfig),color_shading=self.merge_Config.use_color_shading,use_viewDirections=self.merge_Config.use_viewDirections,intrinsicDecompose=self.merge_Config.intrinsicDecompose,only_shadingView=self.merge_Config.only_shadingView)
        broadcast_scalar = lambda x: jnp.broadcast_to(x, rays.near.shape)
        _,s_to_t1 = coord.construct_ray_warps(self.raydist_fn, broadcast_scalar(2), broadcast_scalar(6))


    ray_history = []
    renderings = []
    for i_level in range(self.num_levels):
      # weights = jnp.ones_like(weights)
      is_prop = i_level < (self.num_levels - 1)
      num_samples = self.num_prop_samples if is_prop else self.num_nerf_samples

      # Dilate by some multiple of the expected span of each current interval,
      # with some bias added in.
      dilation = self.dilation_bias + self.dilation_multiplier * (
          init_s_far - init_s_near) / prod_num_samples

      # Record the product of the number of samples seen so far.
      prod_num_samples *= num_samples

      # After the first level (where dilation would be a no-op) optionally
      # dilate the interval weights along each ray slightly so that they're
      # overestimates, which can reduce aliasing.
      use_dilation = self.dilation_bias > 0 or self.dilation_multiplier > 0
      # use_dilation=False
      if i_level > 0 and use_dilation:
        sdist, weights = stepfun.max_dilate_weights(
            sdist,
            weights,
            dilation,
            domain=(init_s_near, init_s_far),
            renormalize=True)
        sdist = sdist[..., 1:-1]
        weights = weights[..., 1:-1]

      # Optionally anneal the weights as a function of training iteration.
      if self.anneal_slope > 0:
        # Schlick's bias function, see https://arxiv.org/abs/2010.09714
        bias = lambda x, s: (s * x) / ((s - 1) * x + 1)
        anneal = bias(train_frac, self.anneal_slope)
      else:
        anneal = 1.

      # anneal=1

      # A slightly more stable way to compute weights**anneal. If the distance
      # between adjacent intervals is zero then its weight is fixed to 0.
      logits_resample = jnp.where(
          sdist[..., 1:] > sdist[..., :-1],
          anneal * jnp.log(weights + self.resample_padding), -jnp.inf)

      # Draw sampled intervals from each ray's current weights.
      key, rng = random_split(rng)
      sdist = stepfun.sample_intervals(
          key,
          sdist,
          logits_resample,
          num_samples,
          single_jitter=self.single_jitter,
          domain=(init_s_near, init_s_far),
          use_gpu_resampling=self.use_gpu_resampling)

      # Optimization will usually go nonlinear if you propagate gradients
      # through sampling.
      if self.stop_level_grad:
        sdist = jax.lax.stop_gradient(sdist)

      # Convert normalized distances to metric distances.
      tdist = s_to_t(sdist)


      gaussians = render.cast_rays(
          tdist,
          rays.origins,
          rays.directions,
          rays.radii,
          self.ray_shape,
          diag=False)

      if self.disable_integration:
        # Setting the covariance of our Gaussian samples to 0 disables the
        # "integrated" part of integrated positional encoding.
        gaussians = (gaussians[0], jnp.zeros_like(gaussians[1]))

      # Push our Gaussians through one of our two MLPs.
      mlp = prop_mlp if is_prop else nerf_mlp
      key, rng = random_split(rng)
      ray_results = mlp(
          key,
          gaussians,
          viewdirs=rays.viewdirs if self.use_viewdirs else None,
          imageplane=rays.imageplane,
          glo_vec=None if is_prop else glo_vec,
          exposure=rays.exposure_values,
      )



      # Get the weights used by volumetric rendering (and our other losses).
      alpha = render.compute_alpha(
          ray_results['density'],
          tdist,
          rays.directions,
          opaque_background=self.opaque_background
      )

      if self.config.use_nerfnormal:
          nerf_normal_mlp = nerf_prop_mlp if is_prop else nerf_nerf_mlp
          key, rng = random_split(rng)
          nerf_results = nerf_normal_mlp(
              key,
              gaussians,
              viewdirs=rays.viewdirs if self.use_viewdirs else None,
              imageplane=rays.imageplane,
              glo_vec=None if is_prop else glo_vec,
              exposure=rays.exposure_values,
          )

          ray_results['normals']=nerf_results['normals']

      S = jnp.array(14)
      rotation = S * jnp.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
      T = S * jnp.array([0.15,0.1, 0.52])


      T = jnp.broadcast_to(T, rays.origins.shape)
      # mlp1=None
      if self.merge :

          # origins=rays.origins
          origins = T + jnp.matmul(rotation, rays.origins[..., None])[...,0]         
          radiis = jnp.broadcast_to(rays.radii/S, rays.radii.shape)        
          directions=jnp.matmul(rotation, rays.directions[..., None])[...,0]
          viewdirs=directions/jnp.linalg.norm(directions, axis=-1, keepdims=True)
        



          P=rays.origins[...,None,:]+(tdist[...,:,None]*rays.directions[...,None,:])
          tdist1_temp=jnp.matmul(rotation, P[..., None])[..., 0] + T[..., None, :] - origins[..., None, :]
          tdist1 = jnp.linalg.norm(tdist1_temp, axis=-1)/jnp.linalg.norm(directions, axis=-1,keepdims=True)

          P1=jnp.array(origins[...,None,:]+(tdist1[...,:,None]*directions[...,None,:]))

          bound=1.5
          boundz=1.5
          x_start0=jnp.where(jnp.abs(P1[..., 0])<bound, jnp.broadcast_to(jnp.arange(0, tdist1.shape[-1]), tdist1.shape), jnp.broadcast_to(1e6, tdist1.shape)).min(axis=-1).astype(jnp.int32)
          x_end0 = jnp.where(jnp.abs(P1[..., 0]) <bound,jnp.broadcast_to(jnp.arange(0, tdist1.shape[-1]), tdist1.shape),jnp.broadcast_to(-1, tdist1.shape)).max(axis=-1).astype(jnp.int32)
          y_start0 = jnp.where(jnp.abs(P1[..., 1]) <bound,jnp.broadcast_to(jnp.arange(0, tdist1.shape[-1]), tdist1.shape),jnp.broadcast_to(1e6, tdist1.shape)).min(axis=-1).astype(jnp.int32)
          y_end0 = jnp.where(jnp.abs(P1[..., 1]) <bound,jnp.broadcast_to(jnp.arange(0, tdist1.shape[-1]), tdist1.shape),jnp.broadcast_to(-1, tdist1.shape)).max(axis=-1).astype(jnp.int32)
          z_start0 = jnp.where(jnp.abs(P1[..., 2]) < boundz,jnp.broadcast_to(jnp.arange(0, tdist1.shape[-1]), tdist1.shape),jnp.broadcast_to(1e6, tdist1.shape)).min(axis=-1).astype(jnp.int32)
          z_end0 = jnp.where(jnp.abs(P1[..., 2]) < boundz,jnp.broadcast_to(jnp.arange(0, tdist1.shape[-1]), tdist1.shape),jnp.broadcast_to(-1, tdist1.shape)).max(axis=1).astype(jnp.int32)
          x_start=jnp.expand_dims(x_start0,-1).astype(jnp.int32)
          y_start = jnp.expand_dims(y_start0,-1).astype(jnp.int32)
          z_start = jnp.expand_dims(z_start0,-1).astype(jnp.int32)
          x_end=jnp.expand_dims(x_end0,-1).astype(jnp.int32)
          y_end = jnp.expand_dims(y_end0,-1).astype(jnp.int32)
          z_end = jnp.expand_dims(z_end0,-1).astype(jnp.int32)
          startid_temp=jnp.concatenate([x_start,y_start,z_start],axis=-1).max(axis=-1)
          endid_temp = jnp.concatenate([x_end, y_end, z_end], axis=-1).min(axis=-1)
          startid=jnp.where(startid_temp>endid_temp,jnp.broadcast_to(0, startid_temp.shape),startid_temp)
          endid=jnp.where(startid_temp>endid_temp,jnp.broadcast_to(0, endid_temp.shape),endid_temp)
         
          startid=jnp.maximum(startid-1,0)
          endid=jnp.minimum(endid+1,num_samples)
          n=90       
          start_raw=jnp.take_along_axis(tdist,startid[...,None],-1)
          end_raw = jnp.take_along_axis(tdist, endid[..., None], -1)
          tdist_lego_raw=jnp.linspace(start_raw, end_raw, n + 1, axis=1).squeeze(-1)
          tdist_lego_raw=tdist_lego_raw.sort(axis=-1)
          P_lego_raw=rays.origins[..., None, :] + (tdist_lego_raw[..., :, None] * rays.directions[..., None, :])
          P_lego=jnp.matmul(rotation, P_lego_raw[..., None])[..., 0] + T[..., None, :]
          tdist_lego=jnp.linalg.norm(P_lego-origins[..., None, :], axis=-1)/jnp.linalg.norm(directions, axis=-1,keepdims=True)
          tdist_lego = tdist_lego.sort(axis=-1)

          # llff
          gaussians_add = render.cast_rays(
              tdist_lego_raw,
              rays.origins,
              rays.directions,
              rays.radii,
              self.ray_shape,
              diag=False)

          if self.disable_integration:
              # Setting the covariance of our Gaussian samples to 0 disables the
              # "integrated" part of integrated positional encoding.
              gaussians_add = (gaussians_add[0], jnp.zeros_like(gaussians_add[1]))
          # Push our Gaussians through one of our two MLPs.
          # mlp = prop_mlp if is_prop else nerf_mlp
          key, rng = random_split(rng)
          ray_results_add = mlp(
              key,
              gaussians_add,
              viewdirs=rays.viewdirs if self.use_viewdirs else None,
              imageplane=rays.imageplane,
              glo_vec=None if is_prop else glo_vec,
              exposure=rays.exposure_values,
          )
          # Get the weights used by volumetric rendering (and our other losses).
          alpha_add = render.compute_alpha(
              ray_results_add['density'],
              tdist_lego_raw,
              rays.directions,
              opaque_background=False
          )





          # lego
          # mlp1 = prop_mlp1 if is_prop else nerf_mlp1
          mlp1 =nerf_mlp1
          key, rng = random_split(rng)
          gaussians_lego = render.cast_rays(
              tdist_lego,
              origins,
              directions,
              radiis,
              self.ray_shape,
              diag=False)
          ray_results_lego = mlp1(
              rng=key,
              gaussians=gaussians_lego,
              viewdirs=viewdirs if self.use_viewdirs else None,
              imageplane=rays.imageplane,
              glo_vec=None if is_prop else glo_vec,
              exposure=rays.exposure_values,
              # mutable={"params"},
          )
          alpha_lego = render.compute_alpha(
              ray_results_lego['density'],
              tdist_lego,
              directions,
              opaque_background=False
              # opaque_background=self.merge_ModelConfig.opaque_background
          )

       
          # secene rgb is rgb,lego rgb is reflectance
          # so secene rgb don't need change,lego rgb need to multiply shading
          lego_normals = ray_results_lego['normals']
          lego_normals_raw = (
              jnp.matmul(jnp.linalg.inv(rotation), lego_normals[..., None])).squeeze(-1)
          lego_normals_raw = ref_utils.l2_normalize(lego_normals_raw)
          use_shadingAndReflectance = True
          if use_shadingAndReflectance:
              if mlp.disable_rgb:
                  lego_shading = jnp.zeros(ray_results_lego['rgb'].shape[:-1] + (1,))
                  ray_results_lego['shading'] = lego_shading
              else:
                  if normal_light is None:
                      print(f"normal_light is None, using default shading")
                  else:
                      PTSInWorlds_lego = origins[..., None, :] + tdist_lego[..., :, None] *directions[...,None, :]
                      pt=(jnp.matmul(jnp.linalg.inv(rotation) , (PTSInWorlds_lego - T[..., None, :])[..., None])).squeeze(-1)
                      pt=(pt[...,:-1,:]+pt[...,1:,:])/2.
                      lego_shading = getLight3D(pt,lego_normals_raw, normal_light)[..., None]
                      lego_shading = lego_shading / self.merge_Config.average_reflectance_level * average_reflectance_level
                      ray_results_lego['shading'] = lego_shading



          # ray_results_lego['reflectance'] = jnp.power(ray_results_lego['reflectance'],1./2.2)
          ray_results_lego['normals'] = lego_normals_raw
          alpha_lego = jnp.where(jnp.abs(P_lego[...,:-1,0]) <bound, alpha_lego, jnp.zeros_like(alpha_lego))
          alpha_lego = jnp.where(jnp.abs(P_lego[...,:-1,1] )<bound, alpha_lego, jnp.zeros_like(alpha_lego))
          alpha_lego = jnp.where(jnp.abs(P_lego[...,:-1,2] )<boundz, alpha_lego, jnp.zeros_like(alpha_lego))
          alpha_lego = jnp.where(jnp.abs(P_lego[...,1:,0] )<bound, alpha_lego, jnp.zeros_like(alpha_lego))
          alpha_lego = jnp.where(jnp.abs(P_lego[...,1:,1] )<bound, alpha_lego, jnp.zeros_like(alpha_lego))
          alpha_lego = jnp.where(jnp.abs(P_lego[...,1:,2] )<boundz, alpha_lego, jnp.zeros_like(alpha_lego))
      
          lego_weights = render.compute_alpha_weights(alpha_lego)[0]
          lego_acc = lego_weights.sum(axis=-1)

          eps = jnp.finfo(jnp.float32).eps
          weights_alpha = alpha_add / (alpha_lego + alpha_add +eps)
          weights_alpha = weights_alpha.reshape(weights_alpha.shape[:] + (-1,))
          alpha_add = jnp.clip(alpha_lego + alpha_add,0,1)
          ones = jnp.ones_like(weights_alpha)

         
          ray_results_add['rgb'] = weights_alpha * ray_results_add['rgb'] + (ones - weights_alpha) * ray_results_lego['rgb']
          ray_results_add['reflectance'] = weights_alpha * ray_results_add['reflectance'] + (ones - weights_alpha) * ray_results_lego['reflectance']
          ray_results_add['shading'] = weights_alpha * ray_results_add['shading'] + (ones - weights_alpha) * ray_results_lego['shading']

          ray_results_add['normals'] = weights_alpha * ray_results_add['normals'] + (ones - weights_alpha) * \
                                       ray_results_lego['normals']
          alpha_change = jnp.where(jnp.abs(P1[..., :-1, 0]) < bound,alpha,-1*jnp.ones_like(alpha))
          alpha_change = jnp.where(jnp.abs(P1[..., :-1, 1]) < bound,alpha_change,-1*jnp.ones_like(alpha))
          alpha_change = jnp.where(jnp.abs(P1[..., :-1, 2]) < boundz,alpha_change,-1*jnp.ones_like(alpha))
          alpha_change = jnp.where(alpha_change < 0, alpha, jnp.zeros_like(alpha))

          tdist_change = jnp.where(jnp.abs(P1[..., 0]) < bound, tdist, 1e7 * jnp.ones_like(tdist))
          tdist_change = jnp.where(jnp.abs(P1[..., 1]) < bound, tdist_change, 1e7 * jnp.ones_like(tdist))
          tdist_change = jnp.where(jnp.abs(P1[..., 2]) < boundz, tdist_change, 1e7 * jnp.ones_like(tdist))
          tdist_change = jnp.where(tdist_change > 1e6, tdist, 1e6 * jnp.ones_like(tdist))



          # set end tdist_change raw
          tdist_change = tdist_change.at[..., -1].set(tdist.at[...,-1].get())


          # TODO:set startid = 1e6
          testid=jnp.array(jnp.arange(0,tdist_change.shape[-1]))
          testid=jnp.broadcast_to(testid,tdist_change.shape)
          startid_test = jnp.tile(jnp.expand_dims(startid,-1), testid.shape[-1])
          endid_test = jnp.tile(jnp.expand_dims(endid, -1), testid.shape[-1])
          tdist_change = jnp.where(testid == startid_test,
                                   1e6* jnp.ones_like(tdist_change), tdist_change)
          tdist_change = jnp.where(testid == endid_test,tdist, tdist_change)

          alpha_change = jnp.where(testid[..., :-1] == startid_test[..., :-1], jnp.zeros_like(alpha_change),
                                   alpha_change)
          alpha_change = jnp.where(testid[..., :-1] == endid_test[..., :-1], alpha,
                                   alpha_change)
         
          alpha_change=jnp.append(alpha_change,jnp.zeros((tdist1.shape[0],1)),axis=1)


          ray_results['rgb']=jnp.append(ray_results['rgb'],jnp.broadcast_to(jnp.array([0,0,0]),(ray_results['rgb'].shape[:-2]+(1,3))),axis=1)
          ray_results['reflectance'] = jnp.append(ray_results['reflectance'], jnp.broadcast_to(jnp.array([0, 0, 0]), (
                      ray_results['reflectance'].shape[:-2] + (1, 3))), axis=1)
          ray_results['shading'] = jnp.append(ray_results['shading'], jnp.broadcast_to(jnp.array([0]), (
                      ray_results['shading'].shape[:-2] + (1, 1))), axis=1)
          ray_results['normals'] = jnp.append(ray_results['normals'], jnp.broadcast_to(jnp.array([0,0,0]), (
                  ray_results['normals'].shape[:-2] + (1, 3))), axis=1)


          sortid = jnp.concatenate([tdist_lego_raw[..., :-1],tdist_change], -1).argsort(axis=-1)
          tdist_sort = jnp.take_along_axis(jnp.concatenate([tdist_lego_raw[..., :-1],tdist_change], -1), sortid,axis=-1)
          alpha_sort = jnp.take_along_axis(jnp.concatenate([alpha_add,alpha_change], -1), sortid[..., :-1],axis=-1)
          color_sort = jnp.take_along_axis(jnp.concatenate([ray_results_add['rgb'],ray_results['rgb']], -2),sortid[..., :-1, None], axis=-2)
          reflectance_sort = jnp.take_along_axis(jnp.concatenate([ray_results_add['reflectance'],ray_results['reflectance']], -2),
                                           sortid[..., :-1, None], axis=-2)
          shading_sort = jnp.take_along_axis(jnp.concatenate([ray_results_add['shading'],ray_results['shading']], -2),
                                           sortid[..., :-1, None], axis=-2)
          normal_sort = jnp.take_along_axis(jnp.concatenate([ray_results_add['normals'],ray_results['normals']], -2),
                                             sortid[..., :-1, None], axis=-2)
          
          alpha_sort = jnp.where(
              tdist_sort[..., :-1] >=tdist_sort[..., 1:] ,
              jnp.broadcast_to(0, alpha_sort.shape),alpha_sort)

          sidst_sort = t_to_s(tdist_sort)
          alpha = alpha_sort
          ray_results['rgb'] = color_sort
          ray_results['reflectance'] = reflectance_sort
          ray_results['shading'] = shading_sort
          ray_results['normals'] = normal_sort
          tdist = tdist_sort
          sdist = sidst_sort

    
      weights = render.compute_alpha_weights(alpha)[0]

      bg_rgbs = self.bg_intensity_range[0]
     
      # RawNeRF exposure logic.
      if rays.exposure_idx is not None:
        # Scale output colors by the exposure.
        ray_results['rgb'] *= rays.exposure_values[..., None, :]
        if self.learned_exposure_scaling:
          exposure_idx = rays.exposure_idx[..., 0]
          # Force scaling offset to always be zero when exposure_idx is 0.
          # This constraint fixes a reference point for the scene's brightness.
          mask = exposure_idx > 0
          # Scaling is parameterized as an offset from 1.
          scaling = 1 + mask[..., None] * exposure_scaling_offsets(exposure_idx)
          ray_results['rgb'] *= scaling[..., None, :]

  
      extra ={
              k: v
              for k, v in ray_results.items()
              if k.startswith('normals') or k in ['roughness']  or k.startswith('shadow') }
      # or k.startswith('P')

      compute_depth_Info={
          "directions":rays.directions,
          "origins":rays.origins,
          "cam2worlds":ViewInfo
      }
      rendering = render.volumetric_rendering(
          ray_results['rgb'],
          weights,
          tdist,
          bg_rgbs,
          rays.far,
          ray_results['reflectance'],
          ray_results['shading'],
          ComputDepthInfo=compute_depth_Info,
          compute_extras=compute_extras,
          extras=extra,
          use_surface=self.config.use_surface,
          merge=self.merge,
         intrinsicDecompose=self.config.intrinsicDecompose)
      if self.merge:
        rendering['start']=startid
        rendering['end'] = endid
        rendering['lego_acc']=lego_acc
     
      if self.config.use_color_shading is True:
          rendering['shading_Color'] = ray_results['shading_Color']
          
      if compute_extras:
        # Collect some rays to visualize directly. By naming these quantities
        # with `ray_` they get treated differently downstream --- they're
        # treated as bags of rays, rather than image chunks.
        n = self.config.vis_num_rays
        rendering['ray_sdist'] = sdist.reshape([-1, sdist.shape[-1]])[:n, :]
        rendering['ray_weights'] = (
            weights.reshape([-1, weights.shape[-1]])[:n, :])
        rgb = ray_results['rgb']
        rendering['ray_rgbs'] = (rgb.reshape((-1,) + rgb.shape[-2:]))[:n, :, :]

      renderings.append(rendering)
      ray_results['sdist'] = jnp.copy(sdist)
      ray_results['weights'] = jnp.copy(weights)
      ray_history.append(ray_results)


    if compute_extras:
      # Because the proposal network doesn't produce meaningful colors, for
      # easier visualization we replace their colors with the final average
      # color.
      weights = [r['ray_weights'] for r in renderings]
      rgbs = [r['ray_rgbs'] for r in renderings]
      final_rgb = jnp.sum(rgbs[-1] * weights[-1][..., None], axis=-2)
      avg_rgbs = [
          jnp.broadcast_to(final_rgb[:, None, :], r.shape) for r in rgbs[:-1]
      ]
      for i in range(len(avg_rgbs)):
        renderings[i]['ray_rgbs'] = avg_rgbs[i]

    return renderings, ray_history


def construct_model(rng, rays, all_config,merge=False,all_config1=None,normal_light=None,nerf_config=None,all_config2=None):
  """Construct a mip-NeRF 360 model.

  Args:
    rng: jnp.ndarray. Random number generator.
    rays: an example of input Rays.
    config: A Config class.

  Returns:
    model: initialized nn.Module, a NeRF model with parameters.
    init_variables: flax.Module.state, initialized NeRF model parameters.
  """
  # Grab just 10 rays, to minimize memory overhead during construction.
  ray = jax.tree_util.tree_map(lambda x: jnp.reshape(x, [-1, x.shape[-1]])[:10],
                               rays)
  # if merge is True:
  #     if model_merge_nerf  is None and model_merge_prop is None:
  #         raise ValueError('must set model_merge first!')
  if merge is True:
      if all_config2 is None:
        model = Model(config=all_config['config'],
                    propMLPConfig=all_config['propMLPConfig'],
                    nerfMLPConfig=all_config['nerfMLPConfig'],
                    merge_propMLPConfig=all_config1['propMLPConfig'],
                    merge_nerfMLPConfig=all_config1['nerfMLPConfig'],
                    merge_ModelConfig=all_config1['modelConfig'],
                    merge_Config=all_config1['config'],
                    nerf_config=nerf_config,
                    ** asdict(all_config['modelConfig']))
      else:
          model = Model(config=all_config['config'],
                    propMLPConfig=all_config['propMLPConfig'],
                    nerfMLPConfig=all_config['nerfMLPConfig'],
                    merge_propMLPConfig=all_config1['propMLPConfig'],
                    merge_nerfMLPConfig=all_config1['nerfMLPConfig'],
                    merge_ModelConfig=all_config1['modelConfig'],
                    merge_Config=all_config1['config'],
                    merge_propMLPConfig2=all_config2['propMLPConfig'],
                    merge_nerfMLPConfig2=all_config2['nerfMLPConfig'],
                    merge_ModelConfig2=all_config2['modelConfig'],
                    merge_Config2=all_config2['config'],
                    nerf_config=nerf_config,
                    ** asdict(all_config['modelConfig']))

  else:
      model = Model(config=all_config['config'],
                      propMLPConfig=all_config['propMLPConfig'],
                      nerfMLPConfig=all_config['nerfMLPConfig'],
                      nerf_config=nerf_config,
                      **asdict(all_config['modelConfig']))

  init_variables = model.init(
          rng,  # The RNG used by flax to initialize random weights.
          rng=None,  # The RNG used by sampling within the model.
          rays=ray,
          train_frac=1.,
          compute_extras=False,
          zero_glo=model.num_glo_features == 0,normal_light=normal_light)
  return model, init_variables


class MLP(nn.Module):
  """A PosEnc MLP."""
  net_depth: int = 8  # The depth of the first part of MLP.
  net_width: int = 256  # The width of the first part of MLP.
  bottleneck_width: int = 256  # The width of the bottleneck vector.
  net_depth_viewdirs: int = 1  # The depth of the second part of ML.
  net_width_viewdirs: int = 128  # The width of the second part of MLP.
  net_activation: Callable[..., Any] = nn.relu  # The activation function.
  min_deg_point: int = 0  # Min degree of positional encoding for 3D points.
  max_deg_point: int = 12  # Max degree of positional encoding for 3D points.
  weight_init: str = 'he_uniform'  # Initializer for the weights of the MLP.
  skip_layer: int = 4  # Add a skip connection to the output of every N layers.
  skip_layer_dir: int = 4  # Add a skip connection to 2nd MLP every N layers.
  num_rgb_channels: int = 3  # The number of RGB channels.
  deg_view: int = 4  # Degree of encoding for viewdirs or refdirs.
  use_reflections: bool = False  # If True, use refdirs instead of viewdirs.
  use_directional_enc: bool = False  # If True, use IDE to encode directions.
  # If False and if use_directional_enc is True, use zero roughness in IDE.
  enable_pred_roughness: bool = False
  # Roughness activation function.
  roughness_activation: Callable[..., Any] = nn.softplus
  roughness_bias: float = -1.  # Shift added to raw roughness pre-activation.
  use_diffuse_color: bool = False  # If True, predict diffuse & specular colors.
  use_specular_tint: bool = False  # If True, predict tint.
  use_n_dot_v: bool = False  # If True, feed dot(n * viewdir) to 2nd MLP.
  bottleneck_noise: float = 0.0  # Std. deviation of noise added to bottleneck.
  density_activation: Callable[..., Any] = nn.softplus  # Density activation.
  density_bias: float = -1.  # Shift added to raw densities pre-activation.
  density_noise: float = 0.  # Standard deviation of noise added to raw density.
  rgb_premultiplier: float = 1.  # Premultiplier on RGB before activation.
  rgb_activation: Callable[..., Any] = nn.sigmoid  # The RGB activation.
  rgb_bias: float = 0.  # The shift added to raw colors pre-activation.
  rgb_padding: float = 0.001  # Padding added to the RGB outputs.
  enable_pred_normals: bool = False  # If True compute predicted normals.
  disable_density_normals: bool = False  # If True don't compute normals.
  disable_rgb: bool = False  # If True don't output RGB.
  warp_fn: Callable[..., Any] = None
  basis_shape: str = 'icosahedron'  # `octahedron` or `icosahedron`.
  basis_subdivisions: int = 2  # Tesselation count. 'octahedron' + 1 == eye(3).
  use_light: bool = False
  net_depth_light: int = 1  # The depth of the third part of ML.
  net_width_light: int = 128  # The width of the third part of MLP.
  num_light_channels: int = 3  # The number of light*wi channels.
  light_activation: Callable[..., Any] = nn.softplus  # The Light activation.
  light_temp_activation: Callable[..., Any] =nn.relu

  use_shading: bool = False
  sh_degree: int =2
  color_shading: bool=False
  use_viewDirections: bool=True

  intrinsicDecompose:bool=False
  only_shadingView:bool=False

  def setup(self):
    # Make sure that normals are computed if reflection direction is used.
    if self.use_reflections and not (self.enable_pred_normals or
                                     not self.disable_density_normals):
      raise ValueError('Normals must be computed for reflection directions.')

    # Precompute and store (the transpose of) the basis being used.
    self.pos_basis_t = jnp.array(
        geopoly.generate_basis(self.basis_shape, self.basis_subdivisions)).T

    # Precompute and define viewdir or refdir encoding function.
    if self.use_directional_enc:
      self.dir_enc_fn = ref_utils.generate_ide_fn(self.deg_view)
    else:

      def dir_enc_fn(direction, _):
        return coord.pos_enc(
            direction, min_deg=0, max_deg=self.deg_view, append_identity=True)

      self.dir_enc_fn = dir_enc_fn

    if self.use_light and not (self.enable_pred_normals or
                                     not self.disable_density_normals):
        raise ValueError('Normals must be computed for reflection directions when use light.')
    if self.use_light and not (self.use_shading):
        raise ValueError('must use_shading  for reflection .')


    if self.use_shading and not (self.enable_pred_normals or
                                     not self.disable_density_normals):
        raise ValueError('Normals must be computed for reflection directions when use shading.')



  @nn.compact
  def __call__(self,
               rng,
               gaussians,
               viewdirs=None,
               imageplane=None,
               glo_vec=None,
               exposure=None,
               ):
    """Evaluate the MLP.

    Args:
      rng: jnp.ndarray. Random number generator.
      gaussians: a tuple containing:                                           /
        - mean: [..., n, 3], coordinate means, and                             /
        - cov: [..., n, 3{, 3}], coordinate covariance matrices.
      viewdirs: jnp.ndarray(float32), [..., 3], if not None, this variable will
        be part of the input to the second part of the MLP concatenated with the
        output vector of the first part of the MLP. If None, only the first part
        of the MLP will be used with input x. In the original paper, this
        variable is the view direction.
      imageplane: jnp.ndarray(float32), [batch, 2], xy image plane coordinates
        for each ray in the batch. Useful for image plane operations such as a
        learned vignette mapping.
      glo_vec: [..., num_glo_features], The GLO vector for each ray.
      exposure: [..., 1], exposure value (shutter_speed * ISO) for each ray.

    Returns:
      rgb: jnp.ndarray(float32), with a shape of [..., num_rgb_channels].
      density: jnp.ndarray(float32), with a shape of [...].
      normals: jnp.ndarray(float32), with a shape of [..., 3], or None.
      normals_pred: jnp.ndarray(float32), with a shape of [..., 3], or None.
      roughness: jnp.ndarray(float32), with a shape of [..., 1], or None.
    """

    dense_layer = functools.partial(
        nn.Dense, kernel_init=getattr(jax.nn.initializers, self.weight_init)())

    density_key, rng = random_split(rng)

    def predict_density(means, covs):
      """Helper function to output density."""
      # Encode input positions

      if self.warp_fn is not None:
        means, covs = coord.track_linearize(self.warp_fn, means, covs)

      lifted_means, lifted_vars = (
          coord.lift_and_diagonalize(means, covs, self.pos_basis_t))
      x = coord.integrated_pos_enc(lifted_means, lifted_vars,
                                   self.min_deg_point, self.max_deg_point)

      inputs = x
      # Evaluate network to produce the output density.
      for i in range(self.net_depth):
        x = dense_layer(self.net_width)(x)
        x = self.net_activation(x)
        if i % self.skip_layer == 0 and i > 0:
          x = jnp.concatenate([x, inputs], axis=-1)
      raw_density = dense_layer(1)(x)[..., 0]  # Hardcoded to a single channel.
      # Add noise to regularize the density predictions if needed.
      if (density_key is not None) and (self.density_noise > 0):
        raw_density += self.density_noise * random.normal(
            density_key, raw_density.shape)
      return raw_density, x

    means, covs = gaussians
    if self.disable_density_normals:
      raw_density, x = predict_density(means, covs)
      raw_grad_density = None
      normals = None
    else:
      # Flatten the input so value_and_grad can be vmap'ed.
      means_flat = means.reshape((-1, means.shape[-1]))
      covs_flat = covs.reshape((-1,) + covs.shape[len(means.shape) - 1:])

      # Evaluate the network and its gradient on the flattened input.
      predict_density_and_grad_fn = jax.vmap(
          jax.value_and_grad(predict_density, has_aux=True), in_axes=(0, 0))
      (raw_density_flat, x_flat), raw_grad_density_flat = (
          predict_density_and_grad_fn(means_flat, covs_flat))

      # Unflatten the output.
      raw_density = raw_density_flat.reshape(means.shape[:-1])
      x = x_flat.reshape(means.shape[:-1] + (x_flat.shape[-1],))
      raw_grad_density = raw_grad_density_flat.reshape(means.shape)

      # Compute normal vectors as negative normalized density gradient.
      # We normalize the gradient of raw (pre-activation) density because
      # it's the same as post-activation density, but is more numerically stable
      # when the activation function has a steep or flat gradient.
      normals = -ref_utils.l2_normalize(raw_grad_density)

    if self.enable_pred_normals:
      grad_pred = dense_layer(3)(x)
      # grad_pred = jax.lax.stop_gradient(grad_pred)
      # Normalize negative predicted gradients to get predicted normal vectors.
      normals_pred = -ref_utils.l2_normalize(grad_pred)
      normals_to_use = normals_pred
      normals_temp=normals
    else:
      grad_pred = None
      normals_pred = None
      normals_to_use = normals

    # Apply bias and activation to raw density
    density = self.density_activation(raw_density + self.density_bias)

    roughness = None
    light=None
    reflectance=None
    shading=None
    shading_Color = None
    if self.disable_rgb:
      rgb = jnp.zeros_like(means)
      reflectance = jnp.zeros_like(means)
      shading = jnp.zeros(means.shape[:-1] + (1,))
      shading_Color=jnp.zeros((1,3))
    else:
      if viewdirs is not None:
        # Output of the first part of MLP.
        if self.bottleneck_width > 0:
          bottleneck = dense_layer(self.bottleneck_width)(x)

          # Add bottleneck noise.
          if (rng is not None) and (self.bottleneck_noise > 0):
            key, rng = random_split(rng)
            bottleneck += self.bottleneck_noise * random.normal(
                key, bottleneck.shape)

          x = [bottleneck]
        else:
          x = []


        if self.only_shadingView:

            # Encode view directions.
            dir_enc = self.dir_enc_fn(viewdirs, roughness)
            dir_enc = jnp.broadcast_to(
                dir_enc[..., None, :],
                bottleneck.shape[:-1] + (dir_enc.shape[-1],))

            # Append view (or reflection) direction encoding to bottleneck vector.
            x_raw=x
            x_raw.append(dir_enc)
            x_raw = jnp.concatenate(x_raw, axis=-1)
            inputs_raw=x_raw
            for i in range(self.net_depth_viewdirs):
                x_raw = dense_layer(self.net_width_viewdirs)(x_raw)
                x_raw = self.net_activation(x_raw)
                if i % self.skip_layer_dir == 0 and i > 0:
                    x_raw = jnp.concatenate([x_raw, inputs_raw], axis=-1)
            shading_raw = dense_layer(1)(x_raw)



        # Encode view (or reflection) directions.
        if self.use_viewDirections:
          # Encode view directions.
          dir_enc = self.dir_enc_fn(viewdirs, roughness)
          dir_enc = jnp.broadcast_to(
              dir_enc[..., None, :],
              bottleneck.shape[:-1] + (dir_enc.shape[-1],))

          # Append view (or reflection) direction encoding to bottleneck vector.
          x.append(dir_enc)

        # Concatenate bottleneck, directional encoding, and GLO.
        x = jnp.concatenate(x, axis=-1)

        # Output of the second part of MLP.
        inputs = x
        for i in range(self.net_depth_viewdirs):
          x = dense_layer(self.net_width_viewdirs)(x)
          x = self.net_activation(x)
          if i % self.skip_layer_dir == 0 and i > 0:
            x = jnp.concatenate([x, inputs], axis=-1)







      # If using diffuse/specular colors, then `rgb` is treated as linear
      # specular color. Otherwise it's treated as the color itself.
      # print(self.num_rgb_channels)
      raw=dense_layer(self.num_rgb_channels)(x)

      color=raw[...,:3]
      if self.intrinsicDecompose:
        reflectance = self.rgb_activation(self.rgb_premultiplier *
                                     color+
                                    self.rgb_bias)
        if self.only_shadingView:
            shading=self.rgb_activation(shading_raw)
        else:
            shading=self.rgb_activation(raw[...,-1])[...,None]

        if self.color_shading:
            shading_color = self.param('shading_color', nn.initializers.ones,
                                       (1, 3),
                                       jnp.float32)
            shading_Color = self.rgb_activation(shading_color)
            # shading_Color = jnp.ones((1, 3))

            rgb = jnp.multiply(reflectance, shading * shading_Color)
        else:

            rgb = reflectance * shading

      else:
          rgb=color
      # Apply padding, mapping color to [-rgb_padding, 1+rgb_padding].
      rgb = rgb * (1 + 2 * self.rgb_padding) - self.rgb_padding

    return dict(
        density=density,
        rgb=rgb,
        raw_grad_density=raw_grad_density,
        grad_pred=grad_pred,
        normals=normals,
        normals_pred=normals_pred,
        # normals_temp=normals_temp,
        roughness=roughness,
        light=light,
        reflectance=reflectance,
        shading=shading,
        shading_Color=shading_Color
    )



class NerfMLP(MLP):
  pass



class PropMLP(MLP):
  pass


def render_image(render_fn: Callable[[jnp.array, utils.Rays],
                                     Tuple[List[Mapping[Text, jnp.ndarray]],
                                           List[Tuple[jnp.ndarray, ...]]]],
                 rays: utils.Rays,
                 rng: jnp.array,
                 config: configs.Config,
                 lightinfo,
                 verbose: bool = True,angle=None,normal_light=None,average_reflectance_level=0.6,ViewInfo=None) -> MutableMapping[Text, Any]:
  """Render all the pixels of an image (in test mode).

  Args:
    render_fn: function, jit-ed render function mapping (rng, rays) -> pytree.
    rays: a `Rays` pytree, the rays to be rendered.
    rng: jnp.ndarray, random number generator (used in training mode only).
    config: A Config class.
    verbose: print progress indicators.

  Returns:
    rgb: jnp.ndarray, rendered color image.
    disp: jnp.ndarray, rendered disparity image.
    acc: jnp.ndarray, rendered accumulated weights per pixel.
  """
  height, width = rays.origins.shape[:2]
  num_rays = height * width
  rays = jax.tree_util.tree_map(lambda r: r.reshape((num_rays, -1)), rays)

  host_id = jax.process_index()
  chunks = []
  idx0s = range(0, num_rays, config.render_chunk_size)

  id=0
  for i_chunk, idx0 in enumerate(idx0s):
    # pylint: disable=cell-var-from-loop
    if verbose and i_chunk % max(1, len(idx0s) // 10) == 0:
      print(f'Rendering chunk {i_chunk}/{len(idx0s)-1}')
    chunk_rays = (
        jax.tree_util.tree_map(
            lambda r: r[idx0:idx0 + config.render_chunk_size], rays))
    actual_chunk_size = chunk_rays.origins.shape[0]
    # jax.debug.print("{}", actual_chunk_size)
    rays_remaining = actual_chunk_size % jax.device_count()
    if rays_remaining != 0:
      padding = jax.device_count() - rays_remaining
      chunk_rays = jax.tree_util.tree_map(
          lambda r: jnp.pad(r, ((0, padding), (0, 0)), mode='edge'), chunk_rays)
    else:
      padding = 0
    # After padding the number of chunk_rays is always divisible by host_count.
    rays_per_host = chunk_rays.origins.shape[0] // jax.process_count()
    start, stop = host_id * rays_per_host, (host_id + 1) * rays_per_host
    chunk_rays = jax.tree_util.tree_map(lambda r: utils.shard(r[start:stop]),
                                        chunk_rays)

    chunk_renderings, _ = render_fn(rng, chunk_rays,lightinfo,angle,normal_light,average_reflectance_level,ViewInfo)

    # Unshard the renderings.
    chunk_renderings = jax.tree_util.tree_map(
        lambda v: utils.unshard(v[0], padding), chunk_renderings)

    id = id + 1

    # Gather the final pass for 2D buffers and all passes for ray bundles.
    chunk_rendering = chunk_renderings[-1]
    for k in chunk_renderings[0]:
      if k.startswith('ray_'):
        chunk_rendering[k] = [r[k] for r in chunk_renderings]

    chunks.append(chunk_rendering)

  # Concatenate all chunks within each leaf of a single pytree.
  rendering = (
      jax.tree_util.tree_map(lambda *args: jnp.concatenate(args), *chunks))
  for k, z in rendering.items():
    if not k.startswith('ray_'):
      # Reshape 2D buffers into original image shape.
      if k!="shading_Color":
        rendering[k] = z.reshape((height, width) + z.shape[1:])

  if config.use_color_shading:
      rendering['shading_Color']=rendering['shading_Color'][0]

  # After all of the ray bundles have been concatenated together, extract a
  # new random bundle (deterministically) from the concatenation that is the
  # same size as one of the individual bundles.
  keys = [k for k in rendering if k.startswith('ray_')]
  if keys:
    num_rays = rendering[keys[0]][0].shape[0]
    ray_idx = random.permutation(random.PRNGKey(0), num_rays)
    ray_idx = ray_idx[:config.vis_num_rays]
    for k in keys:
      rendering[k] = [r[ray_idx] for r in rendering[k]]

  return rendering
