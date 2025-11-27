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

"""Render script."""

import concurrent.futures
import functools
import glob
import os
import time

import cv2
import imageio
from absl import app
from flax.training import checkpoints
import gin
from internal import configs, ref_utils, camera_utils
from internal import datasets_intrinsicnerf as datasets
from internal import models
from internal import train_utils
from internal import utils
import jax
from jax import random
from matplotlib import cm
import mediapy as media
import numpy as np
from flax import linen as nn
import jax.numpy as jnp
from internal.camera_utils import viewmatrix
from internal.hdr_relight.render_script import render_script
from shadowmap import mergeShading, addShadowVSM, getshadowmapHDR, getshadowmap

configs.define_common_flags()
jax.config.parse_flags_with_absl()


def create_videos(config, base_dir, out_dir, out_name, num_frames):
  """Creates videos out of the images saved to disk."""
  names = [n for n in config.checkpoint_dir.split('/') if n]
  # Last two parts of checkpoint path are experiment name and scene name.
  exp_name, scene_name = names[-2:]
  video_prefix = f'{scene_name}_{exp_name}_{out_name}'

  zpad = max(3, len(str(num_frames - 1)))
  idx_to_str = lambda idx: str(idx).zfill(zpad)

  utils.makedirs(base_dir)

  # Load one example frame to get image shape and depth range.
  depth_file = os.path.join(out_dir, f'distance_mean_{idx_to_str(0)}.tiff')
  depth_frame = utils.load_img(depth_file)
  shape = depth_frame.shape
  p = config.render_dist_percentile
  distance_limits = np.percentile(depth_frame.flatten(), [p, 100 - p])
  lo, hi = [config.render_dist_curve_fn(x) for x in distance_limits]
  print(f'Video shape is {shape[:2]}')

  video_kwargs = {
      'shape': shape[:2],
      'codec': 'h264',
      'fps': config.render_video_fps,
      'crf': config.render_video_crf,
  }

  for k in ['color', 'normals', 'acc', 'distance_mean', 'distance_median']:
    video_file = os.path.join(base_dir, f'{video_prefix}_{k}.mp4')
    input_format = 'gray' if k == 'acc' else 'rgb'
    file_ext = 'png' if k in ['color', 'normals'] else 'tiff'
    idx = 0
    file0 = os.path.join(out_dir, f'{k}_{idx_to_str(0)}.{file_ext}')
    if not utils.file_exists(file0):
      print(f'Images missing for tag {k}')
      continue
    print(f'Making video {video_file}...')
    with media.VideoWriter(
        video_file, **video_kwargs, input_format=input_format) as writer:
      for idx in range(num_frames):
        img_file = os.path.join(out_dir, f'{k}_{idx_to_str(idx)}.{file_ext}')
        if not utils.file_exists(img_file):
          ValueError(f'Image file {img_file} does not exist.')
        img = utils.load_img(img_file)
        if k in ['color', 'normals']:
          img = img / 255.
        elif k.startswith('distance'):
          img = config.render_dist_curve_fn(img)
          img = np.clip((img - np.minimum(lo, hi)) / np.abs(hi - lo), 0, 1)
          img = cm.get_cmap('turbo')(img)[..., :3]

        frame = (np.clip(np.nan_to_num(img), 0., 1.) * 255.).astype(np.uint8)
        writer.add_image(frame)
        idx += 1

@gin.configurable
class A(nn.Module):
  a: int = 1


  def setup(self,a1=0):
    print("setA")
    print(a1)
    self.modelb = B()


  def __call__(self,a1):
    print("A")
    print(a1)
    print(self.a)
    print(self.modelb.b)

@gin.configurable
class B(nn.Module):
  b: int = 2


  def __call__(self):
    print("B")
    print(self.b)

def main(unused_argv):


  key = random.PRNGKey(20200823)

  all_config = configs.load_config(save_config=False,finalize_config=False)
  dataset = datasets.load_dataset('test', all_config['config'].data_dir, all_config['config'])


  merge=all_config['modelConfig'].merge
  state_merge_nerf = None
  state_merge_prop = None
  all_config1=None



  if merge is True :
    all_config1 = configs.load_config(save_config=False, gin_configs=['configs/lego.gin'])
    key1,key=random.split(key)
    models1, state1, render_eval_pfn1, _, _ = train_utils.setup_model(all_config1, key1,normal_light=None,nerf_config=None)
    state1 = checkpoints.restore_checkpoint(all_config1['config'].checkpoint_dir, state1)


    state_merge_nerf = state1.params['params']['NerfMLP_0']
    state_merge_prop = state1.params['params']['PropMLP_0']


  _, state0, render_eval_pfn, _, _= train_utils.setup_model(all_config, key,merge=merge,
                                                                  all_config1=all_config1,normal_light=None,nerf_config=None)

  state_raw = checkpoints.restore_checkpoint(all_config['config'].checkpoint_dir,None)

  if merge is True:
    if all_config['config'].intrinsicDecompose:
      if all_config['config'].use_nerfnormal:
        if all_config['config'].nerfnormal_configpath is None:
          raise ValueError('use_nerfnormal need nerfnormal_configpath.')
        state_raw['params'].update({'params': {'PropMLP_0': state_raw['params']['params']['PropMLP_0'],
                                            'NerfMLP_0': state_raw['params']['params']['NerfMLP_0'],
                                            'PropMLP_1': state_raw['params']['params']['PropMLP_1'],
                                            'NerfMLP_1': state_raw['params']['params']['NerfMLP_1'],
                                            'PropMLP_2': state_merge_prop, 'NerfMLP_2': state_merge_nerf}})
      else:
        state_raw['params'].update({'params': {'PropMLP_0': state_raw['params']['params']['PropMLP_0'],
                                               'NerfMLP_0': state_raw['params']['params']['NerfMLP_0'],
                                               'PropMLP_1': state_merge_prop, 'NerfMLP_1': state_merge_nerf}})
    else:
      state_raw['params'].update({'params': {'PropMLP_0': state_raw['params']['params']['PropMLP_0'],
                                          'NerfMLP_0': state_raw['params']['params']['NerfMLP_0'],
                                          'PropMLP_1': state_merge_prop, 'NerfMLP_1': state_merge_nerf}})
  else:
    if all_config['config'].intrinsicDecompose:
      if all_config['config'].use_nerfnormal:
        if all_config['config'].nerfnormal_configpath is None:
          raise ValueError('use_nerfnormal need nerfnormal_configpath.')
        state_raw['params'].update({'params': {'PropMLP_0': state_raw['params']['params']['PropMLP_0'],
                                            'NerfMLP_0': state_raw['params']['params']['NerfMLP_0'],
                                            'PropMLP_1': state_raw['params']['params']['PropMLP_1'],
                                            'NerfMLP_1': state_raw['params']['params']['NerfMLP_1']}})
    else:
      state_raw['params'].update({'params': {'PropMLP_0': state_raw['params']['params']['PropMLP_0'],
                                          'NerfMLP_0': state_raw['params']['params']['NerfMLP_0'],
                                          }})


  if all_config['config'].rawnerf_mode:
    postprocess_fn = dataset.metadata['postprocess_fn']
  else:
    postprocess_fn = lambda z: z


  step = int(state_raw['step'])


  print(f'Rendering checkpoint at step {step}.')

  out_name = 'path_renders' if all_config['config'].render_path else 'test_preds'
  out_name = f'{out_name}_step_{step}'
  base_dir = all_config['config'].render_dir
  if base_dir is None:
    base_dir = os.path.join(all_config['config'].checkpoint_dir, 'render')
  out_dir = os.path.join(base_dir, out_name)
  print(out_dir)
  shadowmapdir = os.path.join(base_dir, "shadowmap")
  if not utils.isdir(out_dir):
    utils.makedirs(out_dir)

  path_fn = lambda x: os.path.join(out_dir, x)

  # Ensure sufficient zero-padding of image indices in output filenames.
  # zpad = max(3, len(str(dataset.size - 1)))
  zpad=3
  idx_to_str = lambda idx: str(idx).zfill(zpad)

  if all_config['config'].render_save_async:
    async_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    async_futures = []
    def save_fn(fn, *args, **kwargs):
      async_futures.append(async_executor.submit(fn, *args, **kwargs))
  else:
    def save_fn(fn, *args, **kwargs):
      fn(*args, **kwargs)

  print(dataset.size)

  filepath = os.path.join(all_config['config'].checkpoint_dir, str(step) + "normalsnew3D.npy")
  normal_light = np.load(filepath)
  for idx in range(dataset.size):
    if idx % all_config['config'].render_num_jobs != all_config['config'].render_job_id:
      continue
    # If current image and next image both already exist, skip ahead.
    idx_str = idx_to_str(idx)
    curr_file = path_fn(f'color_{idx_str}.png')
    next_idx_str = idx_to_str(idx + all_config['config'].render_num_jobs)
    next_file = path_fn(f'color_{next_idx_str}.png')
    if utils.file_exists(curr_file) and utils.file_exists(next_file):
      print(f'Image {idx}/{dataset.size} already exists, skipping')
      continue


    if idx!=144:
      continue
    rays = dataset.generate_ray_batch(idx).rays  # [w,H,...]
    train_frac = 1.

    rendering = models.render_image(
      functools.partial(render_eval_pfn, state_raw['params'], train_frac),
      rays, None, all_config['config'], lightinfo=None, angle=None, normal_light=normal_light,
      average_reflectance_level=all_config['config'].average_reflectance_level,
      ViewInfo=dataset.camtoworlds[idx])

    viewInfo = {
      'camtoworlds': dataset.camtoworlds[idx],
      'pixtocams': dataset.pixtocams,
      'H': dataset.height,
      "W": dataset.width,
    }

    composeRaw = rendering['reflectance'] * rendering['shading']
    save_fn(utils.save_img_u8, composeRaw, path_fn(f'composeRaw_{idx_str}.png'))

    for Lightidx in range(dataset.size):
      if Lightidx % all_config['config'].render_num_jobs != all_config['config'].render_job_id:
        continue


      if Lightidx % 50 != 0:
        continue

      #lightinfo
      info = {
        'camtoworlds': dataset.camtoworlds[Lightidx],
        'K': np.linalg.inv(dataset.pixtocams),
        'H': dataset.height,
        "W": dataset.width,
        "focal": dataset.focal
      }


      shadowmap = getshadowmap(shadowmapdir,Lightidx)
      shadowmap2 = shadowmap * shadowmap

      normalImage = ref_utils.l2_normalize(rendering['normals']) / 2. + 0.5
      normalImage = np.asarray(normalImage) * 255
      guidedImage = np.asarray(rendering['reflectance']) * 255
      normal = cv2.ximgproc.guidedFilter(guidedImage, normalImage, 30, 5) / 255.

      if all_config['config'].dataset_loader == "blender":
        normal = np.where(rendering['acc'][..., None] < 0.3,
                          np.broadcast_to(np.array([0, 0, 1]), normal.shape),
                          normal)

      normal = 2 * (normal - 0.5)
      normal = normal / np.sqrt(
        normal[..., 0] * normal[..., 0] + normal[..., 1] * normal[..., 1] + normal[..., 2] * normal[..., 2])[
        ..., None]
      newshading = mergeShading(normal, info, save_fn, path_fn, idx_str,
                                  distanceShadingWeights=True,
                                  depth_median=rendering['distance_percentile_95'], viewInfo=viewInfo, k=0.0001)


      newshading = newshading / newshading.max()

      shadow_simple = addShadowVSM(rendering['distance_percentile_95'], shadowmap, shadowmap2, viewInfo, info)

      shadow_simple = jnp.clip(shadow_simple, 0, 1)


      if all_config['config'].dataset_loader == "blender":
        newshading = np.where(rendering['acc'][..., None] < 0.3,
                              np.broadcast_to(np.array([1]), newshading.shape),
                              newshading)
        shadow_simple = np.where(rendering['acc'] < 0.3,
                                 np.broadcast_to(np.array([1]), shadow_simple.shape),
                                 shadow_simple)

      shadow_shading = shadow_simple[..., None] * newshading
      rawshading = rendering['shading']
      compose1 = rendering['reflectance'] * (shadow_shading + rawshading) / (shadow_shading + rawshading).max()
      save_fn(utils.save_img_u8, compose1, path_fn(f'compose1_{idx_str}_{Lightidx}.png'))




  if all_config['config'].render_save_async:
      # Wait until all worker threads finish.
    async_executor.shutdown(wait=True)

      # This will ensure that exceptions in child threads are raised to the
      # main thread.
    for future in async_futures:
      future.result()


    time.sleep(1)
    num_files = len(glob.glob(path_fn('acc_*.tiff')))
    time.sleep(10)
    if jax.host_id() == 0 and num_files == dataset.size:
      print(f'All files found, creating videos (job {all_config["config"].render_job_id}).')
      create_videos(all_config['config'], base_dir, out_dir, out_name, dataset.size)

    # A hack that forces Jax to keep all TPUs alive until every TPU is finished.
    x = jax.numpy.ones([jax.local_device_count()])
    x = jax.device_get(jax.pmap(lambda x: jax.lax.psum(x, 'i'), 'i')(x))
    print(x)


if __name__ == '__main__':
  with gin.config_scope('eval'):  # Use the same scope as eval.py
    app.run(main)
