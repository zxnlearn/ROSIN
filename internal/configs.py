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

"""Utility functions for handling configurations."""

import dataclasses
from typing import Any, Callable, Optional, Tuple

from absl import flags
from flax.core import FrozenDict
import gin
from internal import utils
import jax
import jax.numpy as jnp
from flax import linen as nn

gin.add_config_file_search_path('experimental/users/barron/mipnerf360/')

configurables = {
    'jnp': [jnp.reciprocal, jnp.log, jnp.log1p, jnp.exp, jnp.sqrt, jnp.square],
    'jax.nn': [jax.nn.relu, jax.nn.softplus, jax.nn.silu],
    'jax.nn.initializers.he_normal': [jax.nn.initializers.he_normal()],
    'jax.nn.initializers.he_uniform': [jax.nn.initializers.he_uniform()],
    'jax.nn.initializers.glorot_normal': [jax.nn.initializers.glorot_normal()],
    'jax.nn.initializers.glorot_uniform': [
        jax.nn.initializers.glorot_uniform()
    ],
}

for module, configurables in configurables.items():
  for configurable in configurables:
    gin.config.external_configurable(configurable, module=module)


@gin.configurable()
@dataclasses.dataclass
class Config:
  """Configuration flags for everything."""
  dataset_loader: str = 'llff'  # The type of dataset loader to use.
  batching: str = 'all_images'  # Batch composition, [single_image, all_images].
  batch_size: int = 16384  # The number of rays/pixels in each batch.
  patch_size: int = 1  # Resolution of patches sampled for training batches.
  factor: int = 0  # The downsample factor of images, 0 for no downsampling.
  load_alphabetical: bool = True  # Load images in COLMAP vs alphabetical
  # ordering (affects heldout test set).
  forward_facing: bool = False  # Set to True for forward-facing LLFF captures.
  render_path: bool = False  # If True, render a path. Used only by LLFF.
  llffhold: int = 8  # Use every Nth image for the test set. Used only by LLFF.
  # If true, use all input images for training.
  llff_use_all_images_for_training: bool = False
  use_tiffs: bool = False  # If True, use 32-bit TIFFs. Used only by Blender.
  compute_disp_metrics: bool = False  # If True, load and compute disparity MSE.
  compute_normal_metrics: bool = False  # If True, load and compute normal MAE.
  compute_reflectance_metrics: bool = False  # If True, load and compute reflectance.
  compute_shading_metrics: bool = False
  gc_every: int = 10000  # The number of steps between garbage collections.
  disable_multiscale_loss: bool = False  # If True, disable multiscale loss.
  randomized: bool = True  # Use randomized stratified sampling.
  near: float = 2.  # Near plane distance.
  far: float = 6.  # Far plane distance.
  checkpoint_dir: Optional[str] = None  # Where to log checkpoints.
  render_dir: Optional[str] = None  # Output rendering directory.
  data_dir: Optional[str] = None  # Input data directory.
  vocab_tree_path: Optional[str] = None  # Path to vocab tree for COLMAP.
  render_chunk_size: int = 16384  # Chunk size for whole-image renderings.
  num_showcase_images: int = 5  # The number of test-set images to showcase.
  deterministic_showcase: bool = True  # If True, showcase the same images.
  vis_num_rays: int = 16  # The number of rays to visualize.
  # Decimate images for tensorboard (ie, x[::d, ::d]) to conserve memory usage.
  vis_decimate: int = 0
  load_reflectance: bool=False
  load_shading: bool = False
  Distance_aware_sampling: bool =False


  # Only used by train.py:
  max_steps: int = 250000  # The number of optimization steps.
  early_exit_steps: Optional[int] = None  # Early stopping, for debugging.
  checkpoint_every: int = 25000  # The number of steps to save a checkpoint.
  print_every: int = 100  # The number of steps between reports to tensorboard.
  train_render_every: int = 5000  # Steps between test set renders when training
  cast_rays_in_train_step: bool = False  # If True, compute rays in train step.
  data_loss_type: str = 'charb'  # What kind of loss to use ('mse' or 'charb').
  charb_padding: float = 0.001  # The padding used for Charbonnier loss.
  data_loss_mult: float = 1.0  # Mult for the finest data term in the loss.
  data_coarse_loss_mult: float = 0.  # Multiplier for the coarser data terms.
  interlevel_loss_mult: float = 1.0  # Mult. for the loss on the proposal MLP.
  orientation_loss_mult: float = 0.0  # Multiplier on the orientation loss.
  orientation_coarse_loss_mult: float = 0.0  # Coarser orientation loss weights.
  # What that loss is imposed on, options are 'normals' or 'normals_pred'.
  orientation_loss_target: str = 'normals_pred'
  predicted_normal_loss_mult: float = 0.0  # Mult. on the predicted normal loss.
  # Mult. on the coarser predicted normal loss.
  predicted_normal_coarse_loss_mult: float = 0.0
  predicted_reflectance_loss_mult: float = 0.0  # Mult. on the predicted reflectance loss.
  predicted_shading_loss_mult: float = 0.0
  average_reflectance: bool=False
  ln_boundaries:int =200000
  rate_reflectance_loss: float=1.0
  rate_shading_loss: float = 1.0
  use_color_shading: bool =False
  use_viewDirections: bool =True
  use_surface: bool=True
  intrinsicDecompose:bool=False
  use_nerfnormal:bool=False
  nerfnormal_configpath:Optional[str] = None
  only_shadingView:bool=False

  use_residual: bool = False
  shadow_residual: bool = False


  compute_Prenormal_metrics: bool =False
  save_normal_every: int =20000
  Eikonal_coarse_loss_mult :float =0.0
  Eikonal_loss_mult: float = 0.0
  shading_smooth_mult:float=0.0
  Chromaticity_prior_mult:float=0.0
  Reflectance_Sparsity_mult:float=0.0
  NonLocal_Reflectance_Sparsity_mult:float=0.0
  intrinsic_Shading_Smoothness_mult:float=0.0
  normal_shading_constrain:float=0.0


  average_reflectance_level:float=0.6
  normal_smooth_mult:float=0.0

  weight_decay_mults: FrozenDict[str, Any] = FrozenDict({})  # Weight decays.
  # An example that regularizes the NeRF and the first layer of the prop MLP:
  #   weight_decay_mults = {
  #       'NerfMLP_0': 0.00001,
  #       'PropMLP_0/Dense_0': 0.001,
  #   }
  # Any model parameter that isn't specified gets a mult of 0. See the
  # train_weight_l2_* parameters in TensorBoard to know what can be regularized.

  lr_init: float = 0.002  # The initial learning rate.
  lr_final: float = 0.00002  # The final learning rate.
  lr_delay_steps: int = 512  # The number of "warmup" learning steps.
  lr_delay_mult: float = 0.01  # How much sever the "warmup" should be.
  adam_beta1: float = 0.9  # Adam's beta2 hyperparameter.
  adam_beta2: float = 0.999  # Adam's beta2 hyperparameter.
  adam_eps: float = 1e-6  # Adam's epsilon hyperparameter.
  grad_max_norm: float = 0.001  # Gradient clipping magnitude, disabled if == 0.
  grad_max_val: float = 0.  # Gradient clipping value, disabled if == 0.
  distortion_loss_mult: float = 0.01  # Multiplier on the distortion loss.

  # Only used by eval.py:
  eval_only_once: bool = True  # If True evaluate the model only once, ow loop.
  eval_save_output: bool = True  # If True save predicted images to disk.
  eval_save_ray_data: bool = False  # If True save individual ray traces.
  eval_render_interval: int = 1  # The interval between images saved to disk.
  eval_dataset_limit: int = jnp.iinfo(jnp.int32).max  # Num test images to eval.
  eval_quantize_metrics: bool = True  # If True, run metrics on 8-bit images.
  eval_crop_borders: int = 0  # Ignore c border pixels in eval (x[c:-c, c:-c]).

  # Only used by render.py
  render_video_fps: int = 60  # Framerate in frames-per-second.
  render_video_crf: int = 18  # Constant rate factor for ffmpeg video quality.
  render_path_frames: int = 520  # Number of frames in render path.
  z_variation: float = 0.  # How much height variation in render path.
  z_phase: float = 0.  # Phase offset for height variation in render path.
  render_dist_percentile: float = 0.5  # How much to trim from near/far planes.
  render_dist_curve_fn: Callable[..., Any] = jnp.log  # How depth is curved.
  render_path_file: Optional[str] = None  # Numpy render pose file to load.
  render_job_id: int = 0  # Render job id.
  render_num_jobs: int = 1  # Total number of render jobs.
  render_resolution: Optional[Tuple[int, int]] = None  # Render resolution, as
  # (width, height).
  render_focal: Optional[float] = None  # Render focal length.
  render_camtype: Optional[str] = None  # 'perspective', 'fisheye', or 'pano'.
  render_spherical: bool = False  # Render spherical 360 panoramas.
  render_save_async: bool = True  # Save to CNS using a separate thread.

  render_spline_keyframes: Optional[str] = None  # Text file containing names of
  # images to be used as spline
  # keyframes, OR directory
  # containing those images.
  render_spline_n_interp: int = 30  # Num. frames to interpolate per keyframe.
  render_spline_degree: int = 5  # Polynomial degree of B-spline interpolation.
  render_spline_smoothness: float = .03  # B-spline smoothing factor, 0 for
  # exact interpolation of keyframes.
  # Interpolate per-frame exposure value from spline keyframes.
  render_spline_interpolate_exposure: bool = False

  # Flags for raw datasets.
  rawnerf_mode: bool = False  # Load raw images and train in raw color space.
  exposure_percentile: float = 97.  # Image percentile to expose as white.
  num_border_pixels_to_mask: int = 0  # During training, discard N-pixel border
  # around each input image.
  apply_bayer_mask: bool = False  # During training, apply Bayer mosaic mask.
  autoexpose_renders: bool = False  # During rendering, autoexpose each image.
  # For raw test scenes, use affine raw-space color correction.
  eval_raw_affine_cc: bool = False






@gin.configurable()
@dataclasses.dataclass
class ModelConfig:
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
  merge: bool = False

@gin.configurable()
@dataclasses.dataclass
class PropMLPConfig:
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
  num_light_channels: int = 3  # The number of RGB channels.
  light_activation: Callable[..., Any] = nn.softplus  # The Light activation.
  light_temp_activation: Callable[..., Any] = nn.relu

  use_shading: bool = False
  sh_degree: int =2
@gin.configurable()
@dataclasses.dataclass
class NerfMLPConfig:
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
  num_light_channels: int = 3  # The number of RGB channels.
  light_activation: Callable[..., Any] = nn.softplus  # The Light activation.
  light_temp_activation: Callable[..., Any] =nn.relu

  use_shading: bool = False
  sh_degree: int =2



def define_common_flags():
  # Define the flags used by both train.py and eval.py
  flags.DEFINE_string('mode', None, 'Required by GINXM, not used.')
  flags.DEFINE_string('base_folder', None, 'Required by GINXM, not used.')
  flags.DEFINE_multi_string('gin_bindings', None, 'Gin parameter bindings.')
  flags.DEFINE_multi_string('gin_configs', None, 'Gin config files.')


def load_config(save_config=True,gin_configs=None,finalize_config=True):
  """Load the config, and optionally checkpoint it."""
  if gin_configs is not None:
    gin.parse_config_files_and_bindings(
      gin_configs, bindings=None,skip_unknown=True)
  else:
    gin.parse_config_files_and_bindings(
      flags.FLAGS.gin_configs, flags.FLAGS.gin_bindings,finalize_config=finalize_config, skip_unknown=True)


  config = Config()
  modelConfig=ModelConfig()
  propMLPConfig=PropMLPConfig()
  nerfMLPConfig=NerfMLPConfig()

  if save_config and jax.host_id() == 0:
    utils.makedirs(config.checkpoint_dir)
    with utils.open_file(config.checkpoint_dir + '/config.gin', 'w') as f:
      f.write(gin.config_str())
  ALL_Config={
    'config':config,
    'modelConfig':modelConfig,
    'propMLPConfig':propMLPConfig,
    'nerfMLPConfig':nerfMLPConfig
  }
  return ALL_Config


