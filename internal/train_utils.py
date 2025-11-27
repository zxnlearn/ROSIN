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

"""Training step and model creation functions."""

import collections
import functools
import os
from typing import Any, Callable, Dict, MutableMapping, Optional, Text, Tuple

import numpy as np
from flax.core.scope import FrozenVariableDict
from flax.training.train_state import TrainState
from internal import camera_utils
from internal import configs
from internal import datasets_intrinsicnerf as datasets
from internal import image
from internal import math
from internal import models
from internal import ref_utils
from internal import stepfun
from internal import utils
import jax
from jax import random, jit
import jax.numpy as jnp

from flax import traverse_util
import optax
from flax import linen as nn
from flax.core.frozen_dict import freeze

from internal.NormalUtils import saveNormal


def tree_sum(tree):
  return jax.tree_util.tree_reduce(lambda x, y: x + y, tree, initializer=0)


def tree_norm_sq(tree):
  return tree_sum(jax.tree_util.tree_map(lambda x: jnp.sum(x**2), tree))


def tree_norm(tree):
  return jnp.sqrt(tree_norm_sq(tree))


def tree_abs_max(tree):
  return jax.tree_util.tree_reduce(
      lambda x, y: jnp.maximum(x, jnp.max(jnp.abs(y))), tree, initializer=0)


def tree_len(tree):
  return tree_sum(
      jax.tree_util.tree_map(lambda z: jnp.prod(jnp.array(z.shape)), tree))


def summarize_tree(tree, fn, ancestry=(), max_depth=3):
  """Flatten 'tree' while 'fn'-ing values and formatting keys like/this."""
  stats = {}
  for k, v in tree.items():
    name = ancestry + (k,)
    stats['/'.join(name)] = fn(v)
    if hasattr(v, 'items') and len(ancestry) < (max_depth - 1):
      stats.update(summarize_tree(v, fn, ancestry=name, max_depth=max_depth))
  return stats


def compute_data_loss(batch, renderings, rays, config,step):
  """Computes data loss terms for RGB, normal, and depth outputs."""
  data_losses = []
  stats = collections.defaultdict(lambda: [])

  lossmult = rays.lossmult
  lossmult = jnp.broadcast_to(lossmult, batch.rgb[..., :3].shape)
  if config.disable_multiscale_loss:
    lossmult = jnp.ones_like(lossmult)


  for rendering in renderings:
    if config.intrinsicDecompose:
      if config.use_residual:
        if config.shadow_residual:
          shading=jnp.clip((rendering['shading']+rendering['residual']+rendering['residual_shadow']),0,1)
          rgb = rendering['reflectance'] *shading
        else:
          rgb = rendering['reflectance'] * (rendering['shading'] + rendering['residual'])
      else:
        rgb = rendering['reflectance'] * rendering['shading']
    else:
      rgb = rendering['rgb']
        
    resid_sq = (rgb- batch.rgb[..., :3]) ** 2
    if config.use_color_shading and config.intrinsicDecompose:
      if config.dataset_loader == "blender":
        rendering['shading_Color']=(1-batch.alphas)[...,None]*jnp.ones(rendering['shading'].shape[:-1]+(3,))+rendering['shading_Color']*batch.alphas[...,None]
      rgb = rendering['reflectance'] * (rendering['shading'] * rendering['shading_Color'])
      resid_sq = (rgb - batch.rgb[..., :3]) ** 2

    denom = lossmult.sum()

    stats['mses'].append((lossmult * resid_sq).sum() / denom)


    if config.data_loss_type == 'mse':
      data_loss = resid_sq

    elif config.data_loss_type == 'charb':
      # Charbonnier loss.
      data_loss = jnp.sqrt(resid_sq + config.charb_padding**2)
    elif config.data_loss_type == 'rawnerf':
      # Clip raw values against 1 to match sensor overexposure behavior.
      rgb_render_clip = jnp.minimum(1., rendering['rgb'])
      resid_sq_clip = (rgb_render_clip - batch.rgb[..., :3])**2
      # Scale by gradient of log tonemapping curve.
      scaling_grad = 1. / (1e-3 + jax.lax.stop_gradient(rgb_render_clip))
      # Reweighted L2 loss.
      data_loss = resid_sq_clip * scaling_grad**2
    else:
      assert False
    data_losses.append((lossmult * data_loss).sum() / denom)

    if config.compute_disp_metrics:
      # Using mean to compute disparity, but other distance statistics can
      # be used instead.
      disp = 1 / (1 + rendering['distance_mean'])
      stats['disparity_mses'].append(((disp - batch.disps)**2).mean())

    if config.compute_normal_metrics:
      if 'normals' in rendering:
        weights = rendering['acc'] * batch.alphas
        normalized_normals_gt = ref_utils.l2_normalize(batch.normals,jnp)
        normalized_normals = ref_utils.l2_normalize(rendering['normals'],jnp)
        normal_mae = ref_utils.compute_weighted_mae(weights, normalized_normals,
                                                    normalized_normals_gt)
      else:
        # If normals are not computed, set MAE to NaN.
        normal_mae = jnp.nan
      stats['normal_maes'].append(normal_mae)



  data_losses = jnp.array(data_losses)

  loss = (
      config.data_coarse_loss_mult * jnp.sum(data_losses[:-1]) +
      config.data_loss_mult * data_losses[-1]

  )
  stats = {k: jnp.array(stats[k]) for k in stats}
  return loss, stats


def interlevel_loss(ray_history, config):
  """Computes the interlevel loss defined in mip-NeRF 360."""
  # Stop the gradient from the interlevel loss onto the NeRF MLP.
  last_ray_results = ray_history[-1]
  c = jax.lax.stop_gradient(last_ray_results['sdist'])
  w = jax.lax.stop_gradient(last_ray_results['weights'])
  loss_interlevel = 0.
  for ray_results in ray_history[:-1]:
    cp = ray_results['sdist']
    wp = ray_results['weights']
    loss_interlevel += jnp.mean(stepfun.lossfun_outer(c, w, cp, wp))
  return config.interlevel_loss_mult * loss_interlevel


def distortion_loss(ray_history, config):
  """Computes the distortion loss regularizer defined in mip-NeRF 360."""
  last_ray_results = ray_history[-1]
  c = last_ray_results['sdist']
  w = last_ray_results['weights']
  loss = jnp.mean(stepfun.lossfun_distortion(c, w))
  return config.distortion_loss_mult * loss


def orientation_loss(rays, model, ray_history, config):
  """Computes the orientation loss regularizer defined in ref-NeRF."""
  total_loss = 0.
  for i, ray_results in enumerate(ray_history):
    w = ray_results['weights']
    n = ray_results[config.orientation_loss_target]
    if n is None:
      raise ValueError('Normals cannot be None if orientation loss is on.')
    # Negate viewdirs to represent normalized vectors from point to camera.
    v = -1. * rays.viewdirs
    n_dot_v = (n * v[..., None, :]).sum(axis=-1)
    loss = jnp.mean((w * jnp.minimum(0.0, n_dot_v)**2).sum(axis=-1))
    if i < model.num_levels - 1:
      total_loss += config.orientation_coarse_loss_mult * loss
    else:
      total_loss += config.orientation_loss_mult * loss
  return total_loss


def predicted_normal_loss(model, ray_history, config):
  """Computes the predicted normal supervision loss defined in ref-NeRF."""
  total_loss = 0.
  for i, ray_results in enumerate(ray_history):
    w = ray_results['weights']
    n = ray_results['normals_temp']
    n_pred = ray_results['normals_pred']
    if n is None or n_pred is None:
      raise ValueError(
          'Predicted normals and gradient normals cannot be None if '
          'predicted normal loss is on.')
    loss = jnp.mean((w * (1.0 - jnp.sum(n * n_pred, axis=-1))).sum(axis=-1))

    if i < model.num_levels - 1:
      total_loss += config.predicted_normal_coarse_loss_mult * loss
    else:
      total_loss += config.predicted_normal_loss_mult * loss
  return total_loss

def Eikonal_loss(model, ray_history, config):
  total_loss = 0.
  for i, ray_results in enumerate(ray_history):
    # w = ray_results['weights']
    # n = ray_results['normals']
    gradient_error = ray_results['gradient_error']
    if gradient_error is None:
      raise ValueError(
          'Predicted raw_grad_sdf cannot be None if '
          'predicted Eikonal loss is on.')
    # loss = jnp.mean((w * (1.0 - jnp.sum(n * n_pred, axis=-1))).sum(axis=-1))
    loss=gradient_error
    if i < model.num_levels - 1:
      total_loss += config.Eikonal_coarse_loss_mult * loss
    else:
      total_loss += config.Eikonal_loss_mult * loss
  return total_loss

def normal_smooth_loss(batch, normal, rays,config,depth):
  total_loss=0
  lossmult = rays.lossmult

  patch_size = np.maximum(config.patch_size, 1)
  batch_size = config.batch_size // jax.process_count()
  num_patches = batch_size // patch_size ** 2
  num_patches = int(num_patches / 2)


  Neighbour_normal = normal[num_patches:]
  pixel_normal = normal[:num_patches]
  Neighbour_normal = ref_utils.l2_normalize(Neighbour_normal,jnp)
  pixel_normal = ref_utils.l2_normalize(pixel_normal,jnp)
  lossmult = lossmult[num_patches:]
  if config.disable_multiscale_loss:
    lossmult = jnp.ones_like(lossmult)
  if config.dataset_loader == "blender":
    lossmult = (lossmult * batch.alphas[num_patches:, ..., None]) * (lossmult * batch.alphas[:num_patches, ..., None])

  distanceweights=(1.0/(depth*depth))[num_patches:]

  loss =(1.0 - jnp.sum(Neighbour_normal * pixel_normal, axis=-1))*distanceweights
  loss = (loss[...,None] * lossmult).sum() / lossmult.sum()

  total_loss += config.normal_smooth_mult * loss

  return total_loss




def shading_smooth_loss(batch,shading,config):
  total_loss = 0.

  if config.dataset_loader == "blender":
    shadinglossmult = batch.alphas[..., :]
    shading_useAlpha =shading*batch.alphas[...,None]
    shading_mean=shading_useAlpha.sum()/shadinglossmult.sum()
    shading=shading_mean* (1 - batch.alphas[...,None]) +shading*batch.alphas[...,None]

  variance=shading.var()
  total_loss +=config.shading_smooth_mult*variance
  return total_loss

def getChromaticity(color):
  Chromaticity=ref_utils.l2_normalize(color,jnp)
  return Chromaticity
def getSimilarity(I1,I2):
  c1=getChromaticity(I1)
  c2=getChromaticity(I2)
  return jnp.exp(-60*((c1-c2)**2))

def Chromaticity_prior(batch,reflectance,config):

  total_loss=0
  batch_chromaticity=getChromaticity(batch.rgb)
  reflectance_chromaticity=getChromaticity(reflectance)
  loss=(batch_chromaticity-reflectance_chromaticity) ** 2
  total_loss+=config.Chromaticity_prior_mult*loss.mean()
  return total_loss





def Reflectance_prior(batch,reflectance,config):
  total_loss=0
  loss = nn.relu(jnp.abs((batch.rgb-reflectance)**2-0.05))*((1-batch.rgb.max(-1)[...,None])**2)
  total_loss+=config.Reflectance_prior_mult*loss.mean()
  return total_loss

def Reflectance_Sparsity(batch,rays,reflectance,config):

  total_loss=0
  lossmult = rays.lossmult
  patch_size = np.maximum(config.patch_size, 1)
  batch_size = config.batch_size // jax.process_count()
  num_patches= batch_size // patch_size ** 2
  num_patches= int(num_patches / 2)
  Neighbour_x=batch.rgb[num_patches:]
  pixel_x=batch.rgb[:num_patches]

  Neighbour_R=reflectance[num_patches:]
  pixel_R=reflectance[:num_patches]

  lossmult = jnp.broadcast_to(lossmult, batch.rgb[..., :3].shape)[num_patches:]
  if config.disable_multiscale_loss:
    lossmult = jnp.ones_like(lossmult)
  if config.dataset_loader == "blender":
    lossmult = (lossmult * batch.alphas[num_patches:,..., None])*(lossmult * batch.alphas[:num_patches,..., None])

  loss=getSimilarity(pixel_x,Neighbour_x)*((pixel_R-Neighbour_R)**2)
  loss=(loss*lossmult).sum()/lossmult.sum()
  total_loss+=config.Reflectance_Sparsity_mult*loss


  return total_loss

def NonLocal_Reflectance_Sparsity(batch,rays,reflectance,config):

  total_loss=0
  lossmult = rays.lossmult

  patch_size = np.maximum(config.patch_size, 1)
  batch_size = config.batch_size // jax.process_count()
  num_patches = batch_size // patch_size ** 2
  num_patches = int(num_patches / 2)
  farhood_x = batch.rgb[int(num_patches / 2):num_patches]
  pixel_x = batch.rgb[:int(num_patches / 2)]

  farhood_R = reflectance[int(num_patches / 2):num_patches]
  pixel_R = reflectance[:int(num_patches / 2)]

  lossmult = jnp.broadcast_to(lossmult, batch.rgb[..., :3].shape)[:int(num_patches / 2)]
  if config.disable_multiscale_loss:
    lossmult = jnp.ones_like(lossmult)
  if config.dataset_loader == "blender":
    lossmult = (lossmult * batch.alphas[:int(num_patches / 2),..., None])*(lossmult * batch.alphas[int(num_patches / 2):num_patches,..., None])

  loss=getSimilarity(pixel_x,farhood_x)*((pixel_R-farhood_R)**2)
  loss=(loss*lossmult).sum()/lossmult.sum()

  total_loss+=config.NonLocal_Reflectance_Sparsity_mult*loss


  return total_loss

def intrinsic_Shading_Smoothness(batch,rays,shading,config):

  total_loss=0

  lossmult = rays.lossmult


  patch_size = np.maximum(config.patch_size, 1)
  batch_size = config.batch_size // jax.process_count()
  num_patches = batch_size // patch_size ** 2
  num_patches = int(num_patches / 2)
  Neighbour_x = batch.rgb[num_patches:]
  pixel_x = batch.rgb[:num_patches]

  Neighbour_S = shading[num_patches:]
  pixel_S = shading[:num_patches]

  lossmult = jnp.broadcast_to(lossmult, batch.rgb[..., :3].shape)[num_patches:]
  if config.disable_multiscale_loss:
    lossmult = jnp.ones_like(lossmult)
  if config.dataset_loader == "blender":
    lossmult = (lossmult * batch.alphas[num_patches:,..., None])*(lossmult * batch.alphas[:num_patches,..., None])

  # loss=jnp.sum(((pixel_x-Neighbour_x)**2)*((pixel_S-Neighbour_S)**2))
  loss = (((pixel_x - Neighbour_x) ** 2) * ((pixel_S - Neighbour_S) ** 2)*lossmult).sum()/lossmult.sum()
  total_loss+=config.intrinsic_Shading_Smoothness_mult*loss


  return total_loss



def average_reflectance(reflectance,config,batch,rays):
  temp = reflectance
  total_loss = 0

  lossmult = rays.lossmult
  lossmult = jnp.ones_like(lossmult)
  if config.dataset_loader == "blender":
    lossmult = (lossmult * batch.alphas[...,None])
    temp = config.average_reflectance_level * (1 - batch.alphas[..., None]) + reflectance * batch.alphas[..., None]

  # mean_ref_loss = (jnp.abs((temp.max(-1) - config.average_reflectance_level)[...,None]*lossmult)).sum()/lossmult.sum()
  mean_ref_loss = jnp.abs(temp.max(-1).mean() - config.average_reflectance_level)

  total_loss+=mean_ref_loss*0.1
  return total_loss



def normal_shading_constrain(shading,normal,config,batch,rays,depth):
  total_loss = 0

  lossmult = rays.lossmult
  lossmult = jnp.ones_like(lossmult)


  patch_size = np.maximum(config.patch_size, 1)
  batch_size = config.batch_size // jax.process_count()
  num_patches = batch_size // patch_size ** 2
  num_patches = int(num_patches / 2)
  normal1 = ref_utils.l2_normalize(normal[int(num_patches / 2):num_patches],jnp)
  normal2 = ref_utils.l2_normalize(normal[:int(num_patches / 2)],jnp)

  shading1 = shading[int(num_patches / 2):num_patches]
  shading2 = shading[:int(num_patches / 2)]


  normal_similarity = jnp.sum(normal1 * normal2, axis=-1)
  normal_similarity = jnp.clip(normal_similarity, 0, 1).squeeze()
  lossmult=lossmult[int(num_patches / 2):num_patches]
  if config.dataset_loader == "blender":
    alpha=batch.alphas.squeeze()
    lossmult=(lossmult * alpha[int(num_patches / 2):num_patches])*(lossmult * alpha[:int(num_patches / 2)])

  localsearch=True
  distancescore=1
  if localsearch:
    # jax.debug.breakpoint()
    pts=rays.origins+rays.viewdirs*depth[...,None]
    distance=jnp.sqrt(jnp.sum((pts[int(num_patches / 2):num_patches]-pts[:int(num_patches/2)])**2,axis=-1))
    distancescore=1-jnp.tanh(distance*1).squeeze()

  loss = (jnp.abs(jnp.abs(shading1-shading2).squeeze()*normal_similarity*distancescore)*lossmult).sum()/lossmult.sum()
  total_loss += config.normal_shading_constrain * loss.sum()
  return total_loss




def clip_gradients(grad, config):
  """Clips gradients of each MLP individually based on norm and max value."""
  # Clip the gradients of each MLP individually.
  grad_clipped = {'params': {}}
  for k, g in grad['params'].items():
    # Clip by value.
    if config.grad_max_val > 0:
      g = jax.tree_util.tree_map(
          lambda z: jnp.clip(z, -config.grad_max_val, config.grad_max_val), g)

    # Then clip by norm.
    if config.grad_max_norm > 0:
      mult = jnp.minimum(
          1, config.grad_max_norm / (jnp.finfo(jnp.float32).eps + tree_norm(g)))
      g = jax.tree_util.tree_map(lambda z: mult * z, g)  # pylint:disable=cell-var-from-loop

    grad_clipped['params'][k] = g
  grad = type(grad)(grad_clipped)
  return grad


def create_train_step(model: models.Model,
                      config: configs.Config,
                      dataset: Optional[datasets.Dataset] = None):
  """Creates the pmap'ed Nerf training function.

  Args:
    model: The linen model.
    config: The configuration.
    dataset: Training dataset.

  Returns:
    pmap'ed training function.
  """
  if dataset is None:
    camtype = camera_utils.ProjectionType.PERSPECTIVE
  else:
    camtype = dataset.camtype

  def train_step(
      rng,
      state,
      batch,
      cameras,
      train_frac,
      step
  ):
    """One optimization step.

    Args:
      rng: jnp.ndarray, random number generator.
      state: TrainState, state of the model/optimizer.
      batch: dict, a mini-batch of data for training.
      cameras: module containing camera poses.
      train_frac: float, the fraction of training that is complete.

    Returns:
      A tuple (new_state, stats, rng) with
        new_state: TrainState, new training state.
        stats: list. [(loss, psnr), (loss_coarse, psnr_coarse)].
        rng: jnp.ndarray, updated random number generator.
    """
    rng, key = random.split(rng)

    def loss_fn(variables):
      rays = batch.rays
      if config.cast_rays_in_train_step:
        rays = camera_utils.cast_ray_batch(cameras, rays, camtype, xnp=jnp)

      # Indicates whether we need to compute output normal or depth maps in 2D.
      compute_extras = (
          config.compute_disp_metrics or config.compute_normal_metrics or config.compute_reflectance_metrics or config.compute_shading_metrics)

      renderings, ray_history = model.apply(
          variables,
          key if config.randomized else None,
          rays,
          train_frac=train_frac,
          compute_extras=compute_extras,
          zero_glo=False,
          ViewInfo=cameras[1][rays.cam_idx])

      losses = {}


      data_loss, stats = compute_data_loss(batch, renderings, rays, config,step)
      losses['data'] = data_loss

      if config.intrinsicDecompose:
        if config.shading_smooth_mult > 0:
          losses['shading_smooth'] = shading_smooth_loss(batch, renderings[-1]["shading"], config)
        if config.Chromaticity_prior_mult > 0:
          losses['Chromaticity_prior'] = Chromaticity_prior(batch, renderings[-1]["reflectance"], config)

        if config.Reflectance_Sparsity_mult > 0:
          if config.Distance_aware_sampling is False:
            raise ValueError('Reflectance_Sparsity_mult must train with Distance_aware_sampling.')
          losses['Reflectance_Sparsity'] = Reflectance_Sparsity(batch, rays, renderings[-1]["reflectance"], config)
        if config.intrinsic_Shading_Smoothness_mult > 0:
          if config.Distance_aware_sampling is False:
            raise ValueError('intrinsic_Shading_Smoothness must train with Distance_aware_sampling.')
          losses['intrinsic_Shading_Smoothness_mult'] = intrinsic_Shading_Smoothness(batch, rays,
                                                                                     renderings[-1]["shading"], config)
        if config.NonLocal_Reflectance_Sparsity_mult > 0:
          if config.Distance_aware_sampling is False:
            raise ValueError('NonLocal_Reflectance_Sparsity must train with Distance_aware_sampling.')
          losses['NonLocal_Reflectance_Sparsity'] = NonLocal_Reflectance_Sparsity(batch, rays,
                                                                                  renderings[-1]["reflectance"], config)
        if config.normal_smooth_mult > 0:
          if config.Distance_aware_sampling is False:
            raise ValueError('NonLocal_Reflectance_Sparsity must train with Distance_aware_sampling.')
          losses['Normal_smooth_loss'] = normal_smooth_loss(batch,renderings[-1]["normal"], rays,config,renderings[-1]['distance_percentile_95'])

        if config.average_reflectance:
          losses['average_reflectance'] = average_reflectance(renderings[-1]["reflectance"], config, batch,rays)

        if config.normal_shading_constrain > 0:
          losses['normal_shading_constrain'] = normal_shading_constrain(renderings[-1]["shading"],
                                                                        renderings[-1]["normal"], config, batch,rays,renderings[-1]['distance_percentile_95'])




      if config.interlevel_loss_mult > 0:
        losses['interlevel'] = interlevel_loss(ray_history, config)

      if config.distortion_loss_mult > 0:
        losses['distortion'] = distortion_loss(ray_history, config)

      if (config.orientation_coarse_loss_mult > 0 or
          config.orientation_loss_mult > 0):
        losses['orientation'] = orientation_loss(rays, model, ray_history,
                                                 config)

      if (config.predicted_normal_coarse_loss_mult > 0 or
          config.predicted_normal_loss_mult > 0):
        losses['predicted_normals'] = predicted_normal_loss(
            model, ray_history, config)
        # jax.debug.print("{}",losses['predicted_normal,s'])

      if (config.Eikonal_coarse_loss_mult > 0 or
              config.Eikonal_loss_mult > 0):
        losses['Eikonal_loss'] = Eikonal_loss(
          model, ray_history, config)
        jax.debug.print("data{}", losses['data'])
        jax.debug.print("{}",losses['Eikonal_loss'])

      if config.weight_decay_mults:
        it = config.weight_decay_mults.items
        losses['weight'] = jnp.sum(
            jnp.array([m * stats['weight_l2s'][k] for k, m in it()]))
      # jax.debug.print("{}", losses)
      stats['loss'] = jnp.sum(jnp.array(list(losses.values())))
      stats['losses'] = losses

      return stats['loss'], stats

    loss_grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (_, stats), grad = loss_grad_fn(state.params)

    pmean = lambda x: jax.lax.pmean(x, axis_name='batch')
    grad = pmean(grad)
    stats = pmean(stats)

    stats['grad_norms'] = summarize_tree(grad['params'], tree_norm)
    stats['grad_maxes'] = summarize_tree(grad['params'], tree_abs_max)

    grad = clip_gradients(grad, config)

    grad = jax.tree_util.tree_map(jnp.nan_to_num, grad)

    new_state = state.apply_gradients(grads=grad)

    opt_delta = jax.tree_util.tree_map(lambda x, y: x - y, new_state,
                                       state).params['params']
    stats['opt_update_norms'] = summarize_tree(opt_delta, tree_norm)
    stats['opt_update_maxes'] = summarize_tree(opt_delta, tree_abs_max)

    stats['psnrs'] = image.mse_to_psnr(stats['mses'])
    stats['psnr'] = stats['psnrs'][-1]

    if config.compute_reflectance_metrics:
      stats['reflectance_psnrs'] = image.mse_to_psnr(stats['reflectance_mses'])
      stats['reflectance_psnr'] = stats['reflectance_psnrs'][-1]
    # if config.compute_shading_metrics:
    #   stats['shading_psnrs'] = image.mse_to_psnr(stats['shading_mses'])
    #   stats['shading_psnr'] = stats['shading_psnrs'][-1]



    return new_state, stats, rng

  train_pstep = jax.pmap(
      train_step,
      axis_name='batch',
      in_axes=(0, 0, 0, None, None,None),
      donate_argnums=(0, 1))
  return train_pstep
def create_optimizer(
    config: configs.Config,
    variables: FrozenVariableDict,freezeP=None) -> Tuple[TrainState, Callable[[int], float]]:
  """Creates optax optimizer for model training.

  Returns:
    object:
  """
  adam_kwargs = {
      'b1': config.adam_beta1,
      'b2': config.adam_beta2,
      'eps': config.adam_eps,
  }
  lr_kwargs = {
      'max_steps': config.max_steps,
      'lr_delay_steps': config.lr_delay_steps,
      'lr_delay_mult': config.lr_delay_mult,
  }



  def get_lr_fn(lr_init, lr_final):
    return functools.partial(
        math.learning_rate_decay,
        lr_init=lr_init,
        lr_final=lr_final,
        **lr_kwargs)

  lr_fn_main = get_lr_fn(config.lr_init, config.lr_final)
  tx = optax.adam(learning_rate=lr_fn_main, **adam_kwargs)

  tx_freeze=optax.adam(learning_rate=optax.constant_schedule(0), **adam_kwargs)

  if freezeP is not None:
  #   partition_optimizers = {'other': tx, 'freeze': tx_freeze}
  #   param_partitions = freeze(traverse_util.path_aware_map(
  #       lambda path,v: 'freeze' if freezeP[0] in path else 'other', variables))
  #   for i in freezeP:
  #     param_partitions = freeze(traverse_util.path_aware_map(
  #       lambda path,v: 'freeze' if i in path else v, param_partitions))
    param_partitions=variables.unfreeze()
    for i in freezeP:
      param_partitions = traverse_util.path_aware_map(
        lambda path,v: False if i in path else v, param_partitions)
    param_partitions = traverse_util.path_aware_map(
      lambda path, v: False if v is False else True, param_partitions)

    tx = optax.masked(tx, param_partitions)

  return TrainState.create(apply_fn=None, params=variables.unfreeze(), tx=tx), lr_fn_main



def create_render_fn(model: models.Model):
  """Creates pmap'ed function for full image rendering."""


  def render_eval_fn(variables, train_frac,_, rays,lightinfo,angle,normal_light,average_reflectance_level,ViewInfo):
    return jax.lax.all_gather(
        model.apply(
            variables,
            None,  # Deterministic.
            rays,
            train_frac=train_frac,
            compute_extras=True,
        lightInfo=lightinfo,angle=angle,normal_light=normal_light,average_reflectance_level=average_reflectance_level,ViewInfo=ViewInfo),
        axis_name='batch')

  # pmap over only the data input.
  render_eval_pfn = jax.pmap(
      render_eval_fn,
      in_axes=(None, None, None, 0,None,None,None,None,None),
      axis_name='batch',
  )
  return render_eval_pfn


def setup_model(
    all_config: dict,
    rng: jnp.array,
    dataset: Optional[datasets.Dataset] = None,
    merge:bool=False,
    all_config1=None,normal_light=None,nerf_config=None,freezeP=None,all_config2=None,
) -> Tuple[models.Model, TrainState, Callable[
    [FrozenVariableDict, jnp.array, utils.Rays],
    MutableMapping[Text, Any]], Callable[
        [jnp.array, TrainState, utils.Batch, Optional[Tuple[Any, ...]], float],
        Tuple[TrainState, Dict[Text, Any], jnp.array]], Callable[[int], float]]:
  """Creates NeRF model, optimizer, and pmap-ed train/render functions."""

  config=all_config['config']
  dummy_rays = utils.dummy_rays(
      include_exposure_idx=config.rawnerf_mode, include_exposure_values=True)
  model, variables = models.construct_model(rng, dummy_rays, all_config,merge,all_config1=all_config1,nerf_config=nerf_config,all_config2=all_config2)

  state, lr_fn = create_optimizer(config, variables,freezeP)
  render_eval_pfn = create_render_fn(model)
  train_pstep = create_train_step(model, config, dataset=dataset)

  return model, state, render_eval_pfn, train_pstep, lr_fn
