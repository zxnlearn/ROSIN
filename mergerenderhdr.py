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
from shadowmap import mergeShading, addShadowVSM, getshadowmapHDR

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
  if not utils.isdir(out_dir):
    utils.makedirs(out_dir)
  shadowmapdir = os.path.join(base_dir, "shadowmaphdr")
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
    print(f'Render Image {idx}')
    rays = dataset.generate_ray_batch(idx).rays  # [w,H,...]
    # origins.append(rays.origins[0, 0, :])
    train_frac = 1.
    rendering = models.render_image(
      functools.partial(render_eval_pfn, state_raw['params'], train_frac),
      rays, None, all_config['config'], lightinfo=None, angle=None, normal_light=normal_light,
      average_reflectance_level=all_config['config'].average_reflectance_level,
      ViewInfo=dataset.camtoworlds[idx])


    if jax.host_id() != 0:  # Only record via host 0.
      continue

    rendering['rgb'] = postprocess_fn(rendering['rgb'])
    composeRaw = rendering['reflectance'] * rendering['shading']
    save_fn(utils.save_img_u8, composeRaw, path_fn(f'composeRaw_{idx_str}.png'))
    viewInfo = {
      'camtoworlds': dataset.camtoworlds[idx],
      'pixtocams': dataset.pixtocams,
      'H': dataset.height,
      "W": dataset.width,
    }
    hdr_relight = True
    if hdr_relight:
      normal = ref_utils.l2_normalize(rendering['normals'])
      save_fn(utils.save_img_u8, normal / 2. + 0.5,
              path_fn(f'normals0_{idx_str}.png'))
      w2c = np.linalg.inv(np.concatenate([dataset.camtoworlds[idx], np.array([[0, 0, 0, 1]])], axis=0))
      normal = np.dot(w2c[:3, :3], normal.reshape((-1, 3)).T).T
      save_fn(utils.save_img_u8, normal / 2. + 0.5,
              path_fn(f'normals1_{idx_str}.png'))
      normal = np.array([1, -1, 1]) * normal
      normal = normal.reshape((dataset.height, dataset.width, 3))
      normal = ref_utils.l2_normalize(normal)
      save_fn(utils.save_img_u8, normal / 2 + 0.5,
              path_fn(f'normals2_{idx_str}.png'))

      normal = normal.at[..., 1].set(jnp.where(normal[..., 1] > 0.95, -normal[..., 1], normal[..., 1]))

      normalImage = normal / 2. + 0.5
      normalImage = np.asarray(normalImage).astype(np.float32)*255.
      guidedImage = np.asarray(rendering['reflectance']).astype(np.float32)*255.
      normal = cv2.ximgproc.guidedFilter(guidedImage, normalImage, 30, 5)/255.
      normal = 2. * (normal - 0.5)
      save_fn(utils.save_img_u8, normal / 2. + 0.5,
              path_fn(f'normals3_{idx_str}.png'))
      normal_final = ref_utils.l2_normalize(normal)

      save_fn(utils.save_img_u8, rendering['reflectance'],
              path_fn(f'hdr_relight_reflectance_{idx_str}.png'))
      save_fn(utils.save_img_u8, np.ones_like(rendering['reflectance'])[..., 0],
              path_fn(f'hdr_relight_mask_{idx_str}.png'))
      save_fn(utils.save_img_u8, normal_final / 2. + 0.5,
              path_fn(f'hdr_relight_normals_{idx_str}.png'))
      useCameraPose = True
      if useCameraPose:
        c2w = dataset.camtoworlds[144]
        hdr_list = glob.glob("./hdr/*pointlight3gs.txt")
        for hdr in hdr_list:
          name = (hdr.split("/")[-1]).split("_pointlight3gs")[0]
          pointlightAll = np.loadtxt(hdr)
          shadow_shading = 0 * rendering['reflectance']
          skip=False
          for lighti in range(pointlightAll.shape[0]):
            pointlight = np.array([1, 1, -1]) * pointlightAll[lighti][:3]
            pointW = (np.dot(c2w[:3, :3], pointlight.reshape((-1, 3)).T).T + c2w[-1, :3]).reshape(-1)
            pointCam = (np.dot(c2w[:3, :3], np.array([0, 0, 0]).reshape((-1, 3)).T).T + c2w[-1, :3]).reshape(-1)

            if (pointW - pointCam)[-1] > 0.82:
              point_p = dataset.center + (pointW - pointCam) / ((pointW - pointCam)[-1]) * 0.82
            else:
              point_p = dataset.center + (pointW - pointCam)
            lightpose = np.stack([viewmatrix(p - dataset.center, dataset.up, p) for p in point_p.reshape((-1, 3))])
            info = {
              'camtoworlds': lightpose[0],
              'K': np.linalg.inv(dataset.pixtocams),
              'H': dataset.height,
              "W": dataset.width,
              "focal": dataset.focal
            }


            ifmergeShading=True
            if ifmergeShading is True:
              normalImage = ref_utils.l2_normalize(rendering['normals']) / 2. + 0.5
              normalImage = np.asarray(normalImage) * 255
              guidedImage = np.asarray(rendering['reflectance']) * 255
              normal = cv2.ximgproc.guidedFilter(guidedImage, normalImage, 30, 5) / 255.

              if all_config['config'].dataset_loader == "blender":
                normal = np.where(rendering['acc'][..., None] < 0.3, np.broadcast_to(np.array([0, 0, 1]), normal.shape),
                                  normal)
              save_fn(utils.save_img_u8, normal, path_fn(f'Smooth_normal_{idx_str}.png'))
              normal = 2 * (normal - 0.5)
              normal = normal / np.sqrt(normal[..., 0] * normal[..., 0] + normal[..., 1] * normal[..., 1] + normal[..., 2] * normal[..., 2])[..., None]
              newshading = mergeShading(normal, info, save_fn, path_fn, idx_str, distanceShadingWeights=True,
                                        depth_median=rendering['distance_percentile_95'], viewInfo=viewInfo, k=0.01)
              # newshading = newshading / newshading.max()

            ifaddShadowSimple = True
            if ifaddShadowSimple is True:
              shadowmap = getshadowmapHDR(shadowmapdir,name, lighti)
              if shadowmap is None:
                print(f"Find no shadowmap:{name}, skip.")
                skip=True
                break
              shadowmap2 = shadowmap * shadowmap
              shadow_simple = addShadowVSM(rendering['distance_percentile_95'], shadowmap, shadowmap2, viewInfo, info)
              shadow_simple = jnp.clip(shadow_simple, 0.8, 1)



              if all_config['config'].dataset_loader == "blender":
                newshading = np.where(rendering['acc'][..., None] < 0.3,
                                      np.broadcast_to(np.array([1]), newshading.shape),
                                      newshading)
                shadow_simple = np.where(rendering['acc'][..., None] < 0.3,
                                         np.broadcast_to(np.array([1]), shadow_simple[..., None].shape),
                                         shadow_simple[..., None])
              pointlightcolor = pointlightAll[lighti][4:]
              index = [2, 1, 0]
              pointlightcolor = pointlightcolor[..., index]
              shadow_shading = shadow_shading + shadow_simple[..., None] * newshading * pointlightAll[lighti][3]*pointlightcolor


          if skip is False:
            hdr_name = [name]
            SP, SH, diffuseShading = render_script(idx_str, out_dir, hdrname=hdr_name, hdr_id=1, Part=False, partMask=0)
            for hdr_id in range(len(hdr_name)):
              resizeDiffuseColor = cv2.resize(np.transpose(SH[hdr_id], (1, 2, 0)).cpu().numpy(),
                                              (dataset.width, dataset.height))

              hdrResult = 0.5 * resizeDiffuseColor + 1 * (rendering['reflectance'] * shadow_shading) / (
                        rendering['reflectance'] * shadow_shading).max()
              # compose = 0.4 * rendering['reflectance'] * rendering['shading'] + 0.6 * hdrResult

              save_fn(utils.save_img_u8, hdrResult,
                      path_fn(f'hdrResult_{hdr_name[hdr_id]}_{idx_str}.png'))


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
