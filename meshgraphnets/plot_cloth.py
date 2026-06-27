# pylint: disable=g-bad-file-header
# Copyright 2020 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or  implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Plots a cloth trajectory rollout."""

import pickle
import os

from absl import app
from absl import flags

from matplotlib import animation
from matplotlib import cm
from matplotlib import colors
import matplotlib.pyplot as plt
import numpy as np

FLAGS = flags.FLAGS
flags.DEFINE_string('rollout_path', None, 'Path to rollout pickle file')
flags.DEFINE_string('save_path', None,
                    'Optional output path for saving the animation '
                    '(.gif or .html).')


def main(unused_argv):
  with open(FLAGS.rollout_path, 'rb') as fp:
    rollout_data = pickle.load(fp)

  fig = plt.figure(figsize=(20, 7))
  ax_gt = fig.add_subplot(131, projection='3d')
  ax_pred = fig.add_subplot(132, projection='3d')
  ax_err = fig.add_subplot(133, projection='3d')
  skip = 10
  num_steps = rollout_data[0]['gt_pos'].shape[0]
  num_frames = len(rollout_data) * num_steps // skip

  # compute bounds
  bounds = []
  for trajectory in rollout_data:
    bb_min = trajectory['gt_pos'].min(axis=(0, 1))
    bb_max = trajectory['gt_pos'].max(axis=(0, 1))
    bounds.append((bb_min, bb_max))
  global_error_max = max(
      np.linalg.norm(
          trajectory['pred_pos'] - trajectory['gt_pos'], axis=-1).max()
      for trajectory in rollout_data)
  error_norm = colors.Normalize(vmin=0.0, vmax=global_error_max)
  error_mappable = cm.ScalarMappable(norm=error_norm, cmap='inferno')
  error_mappable.set_array([])
  fig.colorbar(error_mappable, ax=ax_err, fraction=0.046, pad=0.04,
               label='Position Error')

  def _draw_surface(ax, pos, faces, bound, title):
    ax.cla()
    ax.set_xlim([bound[0][0], bound[1][0]])
    ax.set_ylim([bound[0][1], bound[1][1]])
    ax.set_zlim([bound[0][2], bound[1][2]])
    ax.plot_trisurf(pos[:, 0], pos[:, 1], faces, pos[:, 2], shade=True)
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')

  def _draw_error_surface(ax, gt_pos, pred_pos, faces, bound, title):
    ax.cla()
    ax.set_xlim([bound[0][0], bound[1][0]])
    ax.set_ylim([bound[0][1], bound[1][1]])
    ax.set_zlim([bound[0][2], bound[1][2]])
    vertex_error = np.linalg.norm(pred_pos - gt_pos, axis=-1)
    face_error = vertex_error[faces].mean(axis=1)
    surface = ax.plot_trisurf(
        pred_pos[:, 0], pred_pos[:, 1], faces, pred_pos[:, 2],
        cmap='inferno', shade=False, linewidth=0.2, antialiased=True)
    surface.set_array(face_error)
    surface.set_clim(0.0, global_error_max)
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')

  def animate(num):
    step = (num * skip) % num_steps
    traj = (num * skip) // num_steps
    bound = bounds[traj]
    faces = rollout_data[traj]['faces'][step]
    gt_pos = rollout_data[traj]['gt_pos'][step]
    pred_pos = rollout_data[traj]['pred_pos'][step]

    _draw_surface(ax_gt, gt_pos, faces, bound,
                  'Ground Truth | Trajectory %d Step %d' % (traj, step))
    _draw_surface(ax_pred, pred_pos, faces, bound,
                  'Prediction | Trajectory %d Step %d' % (traj, step))
    _draw_error_surface(ax_err, gt_pos, pred_pos, faces, bound,
                        'Prediction Error Heatmap')

    fig.suptitle('Cloth Rollout Comparison', fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    return fig,

  ani = animation.FuncAnimation(fig, animate, frames=num_frames, interval=100)
  if FLAGS.save_path:
    output_ext = os.path.splitext(FLAGS.save_path)[1].lower()
    if output_ext == '.gif':
      ani.save(FLAGS.save_path, writer='pillow')
    elif output_ext == '.html':
      with open(FLAGS.save_path, 'w') as fp:
        fp.write(ani.to_jshtml())
    else:
      raise ValueError('Unsupported save format: %s. Use .gif or .html.'
                       % output_ext)
  plt.show(block=True)


if __name__ == '__main__':
  app.run(main)
