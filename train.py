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

"""Training script."""
import concurrent.futures
import functools
import gc
import os
import time

from absl import app
import flax
from flax.metrics import tensorboard
from flax.training import checkpoints
import gin
from internal import configs, ref_utils
from internal import datasets_intrinsicnerf as datasets
from internal import image
from internal import models
from internal import train_utils
from internal import utils
from internal import vis
import jax
from jax import random
import jax.numpy as jnp
import numpy as np
from flax import traverse_util
import optax
from flax.core.frozen_dict import freeze
from flax.training.train_state import TrainState
from shutil import copyfile

from internal.NormalUtils import saveNormal,saveNormal3D
from internal.train_utils import create_optimizer
from internal import image as lib_image
configs.define_common_flags()
jax.config.parse_flags_with_absl()

TIME_PRECISION = 1000  # Internally represent integer times in milliseconds.


def file_backup(self):
  dir_lis = self.conf['general.recording']
  os.makedirs(os.path.join(self.base_exp_dir, 'recording'), exist_ok=True)
  for dir_name in dir_lis:
    cur_dir = os.path.join(self.base_exp_dir, 'recording', dir_name)
    os.makedirs(cur_dir, exist_ok=True)
    files = os.listdir(dir_name)
    for f_name in files:
      if f_name[-3:] == '.py':
        copyfile(os.path.join(dir_name, f_name), os.path.join(cur_dir, f_name))

  copyfile(self.conf_path, os.path.join(self.base_exp_dir, 'recording', 'config.conf'))


def getSurfaceP(depth_median, viewInfo):
  view_cam2worlds = viewInfo['camtoworlds']
  view_R = view_cam2worlds[:3, :-1]
  view_T = view_cam2worlds[:3, -1]
  view_pixtocams = viewInfo['pixtocams']
  view_H = viewInfo['H']
  view_W = viewInfo['W']
  # focal = viewInfo['focal'] * 0.001
  i, j = np.meshgrid(np.arange(view_W, dtype=np.float32), np.arange(view_H, dtype=np.float32),
                     indexing='xy')
  viewpts = np.stack([i, j, np.ones_like(i)], -1)

  cameraViewpts = np.matmul(view_pixtocams, viewpts[..., None])
  cameraViewpts = jnp.matmul(jnp.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]), cameraViewpts)
  cameraViewpts = cameraViewpts / cameraViewpts[..., -1, :][..., None] * (
          -1 * depth_median[..., None, None])
  worldpts = np.matmul(view_R, cameraViewpts) + view_T[..., None]
  return worldpts


def main(unused_argv):
  rng = random.PRNGKey(20200823)
  # Shift the numpy random seed by host_id() to shuffle data loaded by different
  # hosts.
  np.random.seed(20201473 + jax.host_id())

  all_config = configs.load_config(save_config=True,finalize_config=False)

  if all_config['config'].batch_size % jax.device_count() != 0:
    raise ValueError('Batch size must be divisible by the number of devices.')

  dataset = datasets.load_dataset('train', all_config['config'].data_dir, all_config['config'])
  test_dataset = datasets.load_dataset('test', all_config['config'].data_dir, all_config['config'])

  np_to_jax = lambda x: jnp.array(x) if isinstance(x, np.ndarray) else x
  cameras = tuple(np_to_jax(x) for x in dataset.cameras)

  if all_config['config'].rawnerf_mode:
    postprocess_fn = test_dataset.metadata['postprocess_fn']
  else:
    postprocess_fn = lambda z, _=None: z

  freezeP =None
  state1=None
  all_config1 = None



  rng, key = random.split(rng)
  setup = train_utils.setup_model(all_config, key, dataset=dataset,nerf_config=all_config1,freezeP=freezeP)
  model, state, render_eval_pfn, train_pstep, lr_fn = setup

  variables = state.params
  num_params = jax.tree_util.tree_reduce(
      lambda x, y: x + jnp.prod(jnp.array(y.shape)), variables, initializer=0)
  print(f'Number of parameters being optimized: {num_params}')

  if (dataset.size > model.num_glo_embeddings and model.num_glo_features > 0):
    raise ValueError(f'Number of glo embeddings {model.num_glo_embeddings} '
                     f'must be at least equal to number of train images '
                     f'{dataset.size}')

  if all_config['config'].render_save_async:
    async_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)
    async_futures = []
    def save_fn(fn, *args, **kwargs):
      async_futures.append(async_executor.submit(fn, *args, **kwargs))
  else:
    def save_fn(fn, *args, **kwargs):
      fn(*args, **kwargs)





  if not utils.isdir(all_config['config'].checkpoint_dir):
    utils.makedirs(all_config['config'].checkpoint_dir)



  state = checkpoints.restore_checkpoint(all_config['config'].checkpoint_dir, state)

  # Resume training at the step of the last checkpoint.
  init_step = state.step + 1
  state = flax.jax_utils.replicate(state)


  if jax.host_id() == 0:
    summary_writer = tensorboard.SummaryWriter(all_config['config'].checkpoint_dir)
    if all_config['config'].rawnerf_mode:
      for name, data in zip(['train', 'test'], [dataset, test_dataset]):
        # Log shutter speed metadata in TensorBoard for debug purposes.
        for key in ['exposure_idx', 'exposure_values', 'unique_shutters']:
          summary_writer.text(f'{name}_{key}', str(data.metadata[key]), 0)

  # Prefetch_buffer_size = 3 x batch_size.
  pdataset = flax.jax_utils.prefetch_to_device(dataset, 3)
  rng = rng + jax.host_id()  # Make random seed separate across hosts.
  rngs = random.split(rng, jax.local_device_count())  # For pmapping RNG keys.
  gc.disable()  # Disable automatic garbage collection for efficiency.
  total_time = 0
  total_steps = 0
  reset_stats = True
  if all_config['config'].early_exit_steps is not None:
    num_steps = all_config['config'].early_exit_steps
  else:
    num_steps = all_config['config'].max_steps

  step=init_step

  for step, batch in zip(range(init_step, num_steps + 1), pdataset):

    if reset_stats and (jax.host_id() == 0):
      stats_buffer = []
      train_start_time = time.time()
      reset_stats = False

    learning_rate = lr_fn(step)
    train_frac = jnp.clip((step - 1) / (all_config['config'].max_steps - 1), 0, 1)

    state, stats, rngs = train_pstep(
        rngs,
        state,
        batch,
        cameras,
        train_frac,
        step
    )


    if step % all_config['config'].gc_every == 0:
      gc.collect()  # Disable automatic garbage collection for efficiency.

    # Log training summaries. This is put behind a host_id check because in
    # multi-host evaluation, all hosts need to run inference even though we
    # only use host 0 to record results.
    if jax.host_id() == 0:
      stats = flax.jax_utils.unreplicate(stats)

      stats_buffer.append(stats)

      if step == init_step or step % all_config['config'].print_every == 0:
        elapsed_time = time.time() - train_start_time
        steps_per_sec = all_config['config'].print_every / elapsed_time
        rays_per_sec = all_config['config'].batch_size * steps_per_sec

        # A robust approximation of total training time, in case of pre-emption.
        total_time += int(round(TIME_PRECISION * elapsed_time))
        total_steps += all_config['config'].print_every
        approx_total_time = int(round(step * total_time / total_steps))

        # Transpose and stack stats_buffer along axis 0.
        fs = [flax.traverse_util.flatten_dict(s, sep='/') for s in stats_buffer]
        stats_stacked = {k: jnp.stack([f[k] for f in fs]) for k in fs[0].keys()}

        # Split every statistic that isn't a vector into a set of statistics.
        stats_split = {}
        for k, v in stats_stacked.items():
          if v.ndim not in [1, 2] and v.shape[0] != len(stats_buffer):
            raise ValueError('statistics must be of size [n], or [n, k].')
          if v.ndim == 1:
            stats_split[k] = v
          elif v.ndim == 2:
            for i, vi in enumerate(tuple(v.T)):
              stats_split[f'{k}/{i}'] = vi

        # Summarize the entire histogram of each statistic.
        for k, v in stats_split.items():
          summary_writer.histogram('train_' + k, v, step)

        # Take the mean and max of each statistic since the last summary.
        avg_stats = {k: jnp.mean(v) for k, v in stats_split.items()}
        max_stats = {k: jnp.max(v) for k, v in stats_split.items()}

        summ_fn = lambda s, v: summary_writer.scalar(s, v, step)  # pylint:disable=cell-var-from-loop

        # Summarize the mean and max of each statistic.
        for k, v in avg_stats.items():
          summ_fn(f'train_avg_{k}', v)
        for k, v in max_stats.items():
          summ_fn(f'train_max_{k}', v)

        summ_fn('train_num_params', num_params)
        summ_fn('train_learning_rate', learning_rate)
        summ_fn('train_steps_per_sec', steps_per_sec)
        summ_fn('train_rays_per_sec', rays_per_sec)

        summary_writer.scalar('train_avg_psnr_timed', avg_stats['psnr'],
                              total_time // TIME_PRECISION)
        summary_writer.scalar('train_avg_psnr_timed_approx', avg_stats['psnr'],
                              approx_total_time // TIME_PRECISION)

        if dataset.metadata is not None and model.learned_exposure_scaling:
          params = state.params['params']
          scalings = params['exposure_scaling_offsets']['embedding'][0]
          num_shutter_speeds = dataset.metadata['unique_shutters'].shape[0]
          for i_s in range(num_shutter_speeds):
            for j_s, value in enumerate(scalings[i_s]):
              summary_name = f'exposure/scaling_{i_s}_{j_s}'
              summary_writer.scalar(summary_name, value, step)

        precision = int(np.ceil(np.log10(all_config['config'].max_steps))) + 1
        avg_loss = avg_stats['loss']
        avg_psnr = avg_stats['psnr']
        str_losses = {  # Grab each "losses_{x}" field and print it as "x[:4]".
            k[7:11]: (f'{v:0.5f}' if v >= 1e-4 and v < 10 else f'{v:0.1e}')
            for k, v in avg_stats.items()
            if k.startswith('losses/')
        }
        if all_config['config'].compute_reflectance_metrics:
          avg_reflectance = avg_stats['reflectance_psnr']
          print(f'{step:{precision}d}' + f'/{all_config["config"].max_steps:d}: ' +
                f'loss={avg_loss:0.5f}, ' + f'psnr={avg_psnr:6.3f}, ' + f'reflectance_psnr={avg_reflectance:6.3f}, ' +
                f'lr={learning_rate:0.6e} | ' +
                ', '.join([f'{k}={s}' for k, s in str_losses.items()]) +
                f', {rays_per_sec:0.0f} r/s')
        # elif all_config['config'].compute_shading_metrics:
        #   avg_shading = avg_stats['shading_psnr']
        #   print(f'{step:{precision}d}' + f'/{all_config["config"].max_steps:d}: ' +
        #         f'loss={avg_loss:0.5f}, ' + f'psnr={avg_psnr:6.3f}, ' + f'shading_psnr={avg_shading:6.3f}, ' +
        #         f'lr={learning_rate:0.6e}  ' + f'lr_sh={learning_rate_sh:0.6e} | '+
        #         ', '.join([f'{k}={s}' for k, s in str_losses.items()]) +
        #         f', {rays_per_sec:0.0f} r/s')
        else:
          print(f'{step:{precision}d}' + f'/{all_config["config"].max_steps:d}: ' +
              f'loss={avg_loss:0.5f}, ' + f'psnr={avg_psnr:6.3f}, '
              f'lr={learning_rate:0.6e} | ' +
              ', '.join([f'{k}={s}' for k, s in str_losses.items()]) +
              f', {rays_per_sec:0.0f} r/s')


        # Reset everything we are tracking between summarizations.
        reset_stats = True

      if step == 1 or step % all_config['config'].checkpoint_every == 0:
        state_to_save = jax.device_get(
            flax.jax_utils.unreplicate(state))
        checkpoints.save_checkpoint(
            all_config['config'].checkpoint_dir, state_to_save, int(step), keep=100)
      path_fn = lambda x: os.path.join(all_config['config'].checkpoint_dir, str(step) + x)




    # Test-set evaluation.
    if all_config['config'].train_render_every > 0 and step % all_config['config'].train_render_every == 0:

      eval_variables = flax.jax_utils.unreplicate(state).params
      test_case,cam_id = next(test_dataset)

      useCameraPose = True
      if useCameraPose:
        info = {
          # 'pose':dataset.poses[120],
          'camtoworlds': test_dataset.camtoworlds[0],
          # 'camtoworlds':dataset.camtoworlds[120],
          'K': np.linalg.inv(test_dataset.pixtocams),
          'H': test_dataset.height,
          "W": test_dataset.width,
          "focal": test_dataset.focal
        }
      rendering = models.render_image(
          functools.partial(render_eval_pfn, eval_variables, train_frac),
          test_case.rays, rngs[0], all_config['config'],lightinfo=info,average_reflectance_level=all_config['config'].average_reflectance_level)
      save_fn(utils.save_img_u8, rendering['reflectance'] * rendering['shading'], path_fn(f'compose_{step}.png'))


  IDS_save = np.linspace(0, dataset.camtoworlds.shape[0] - 1, 6, dtype=jnp.int32)
  normals_save = []
  pts_save = []
  shading_save = []

  for id_save in IDS_save:
    rays_save3D = dataset.generate_ray_batch(id_save).rays

    eval_variables = flax.jax_utils.unreplicate(state).params
    rendering = models.render_image(
      functools.partial(render_eval_pfn, eval_variables, 1),
      rays_save3D, rngs[0], all_config['config'], lightinfo=None,
      average_reflectance_level=all_config['config'].average_reflectance_level,
      ViewInfo=None)
    depth_median = rendering['distance_percentile_95']
    viewInfo = {
      'camtoworlds': dataset.camtoworlds[id_save],
      'pixtocams': dataset.pixtocams,
      'H': dataset.height,
      "W": dataset.width,
    }
    surfaceP = getSurfaceP(depth_median, viewInfo)
    dowsampleFactor = 15
    downsampleHid = np.linspace(0, dataset.height - 1, dataset.height // dowsampleFactor, dtype=jnp.int32)
    downsampleWid = np.linspace(0, dataset.width - 1, dataset.width // dowsampleFactor, dtype=jnp.int32)

    normal_down = ref_utils.l2_normalize(rendering['normals'])[downsampleHid][:, downsampleWid]
    shading_down = rendering['shading'][downsampleHid][:, downsampleWid]
    pts_down = surfaceP[downsampleHid][:, downsampleWid]

    normals_save.append(normal_down.astype(np.float16))
    shading_save.append(shading_down.astype(np.float16))
    pts_save.append(pts_down.astype(np.float16))

  normals_save = np.stack(normals_save, 0).reshape((-1, 3))
  pts_save = np.stack(pts_save, 0).reshape((-1, 3))
  shading_save = np.stack(shading_save, 0).reshape((-1, 1))

  filepath = os.path.join(all_config['config'].checkpoint_dir, str(step) + "normalsnew3D.npy")
  saveNormal3D(pts_save, normals_save, shading_save, filepath)


  if jax.host_id() == 0 and all_config['config'].max_steps % all_config['config'].checkpoint_every != 0:
    state = jax.device_get(flax.jax_utils.unreplicate(state))
    checkpoints.save_checkpoint(
        all_config['config'].checkpoint_dir, state, int(all_config['config'].max_steps), keep=100)






if __name__ == '__main__':
  with gin.config_scope('train'):
    app.run(main)
