"""Plots deforming_plate rollout comparisons."""

import collections
import os
import pickle

from absl import app
from absl import flags
from matplotlib import animation
from matplotlib import cm
from matplotlib import colors
import matplotlib.pyplot as plt
import numpy as np


FLAGS = flags.FLAGS
flags.DEFINE_string('rollout_path', None, 'Path to rollout pickle file.')
flags.DEFINE_string('save_path', None,
                    'Optional output path for saving animation (.gif/.html).')
flags.DEFINE_enum('color_by', 'position_error',
                  ['position_error', 'stress_error', 'pred_stress'],
                  'Quantity shown in the third subplot.')


def _surface_faces(tets):
  """Returns boundary triangle faces from tetrahedral cells."""
  face_counter = collections.Counter()
  faces = []
  for tet in np.asarray(tets, dtype=np.int64):
    tet_faces = [
        (tet[0], tet[1], tet[2]),
        (tet[0], tet[1], tet[3]),
        (tet[0], tet[2], tet[3]),
        (tet[1], tet[2], tet[3])]
    for face in tet_faces:
      key = tuple(sorted(face))
      face_counter[key] += 1
      faces.append((key, face))
  return np.asarray([face for key, face in faces if face_counter[key] == 1],
                    dtype=np.int32)


def _draw_surface(ax, pos, faces, bound, title, values=None, norm=None,
                  cmap='inferno'):
  ax.cla()
  ax.set_xlim([bound[0][0], bound[1][0]])
  ax.set_ylim([bound[0][1], bound[1][1]])
  ax.set_zlim([bound[0][2], bound[1][2]])
  if values is None:
    ax.plot_trisurf(pos[:, 0], pos[:, 1], faces, pos[:, 2], shade=True,
                    linewidth=0.15, antialiased=True)
  else:
    face_values = values[faces].mean(axis=1)
    surface = ax.plot_trisurf(
        pos[:, 0], pos[:, 1], faces, pos[:, 2], cmap=cmap, shade=False,
        linewidth=0.15, antialiased=True)
    surface.set_array(face_values)
    surface.set_clim(norm.vmin, norm.vmax)
  ax.set_title(title)
  ax.set_xlabel('x')
  ax.set_ylabel('y')
  ax.set_zlabel('z')


def main(unused_argv):
  with open(FLAGS.rollout_path, 'rb') as fp:
    rollout_data = pickle.load(fp)

  fig = plt.figure(figsize=(20, 7))
  ax_gt = fig.add_subplot(131, projection='3d')
  ax_pred = fig.add_subplot(132, projection='3d')
  ax_metric = fig.add_subplot(133, projection='3d')
  skip = 10
  num_steps = rollout_data[0]['gt_pos'].shape[0]
  num_frames = len(rollout_data) * num_steps // skip

  surface_cache = {}
  bounds = []
  metric_max = 0.0
  for traj_index, trajectory in enumerate(rollout_data):
    bb_min = trajectory['gt_pos'].min(axis=(0, 1))
    bb_max = trajectory['gt_pos'].max(axis=(0, 1))
    bounds.append((bb_min, bb_max))
    cells = trajectory['cells'][0]
    surface_cache[traj_index] = _surface_faces(cells)
    if FLAGS.color_by == 'position_error':
      metric = np.linalg.norm(trajectory['pred_pos'] - trajectory['gt_pos'],
                              axis=-1)
    elif FLAGS.color_by == 'stress_error':
      metric = np.abs(trajectory['pred_stress'][..., 0] -
                      trajectory['gt_stress'][..., 0])
    else:
      metric = trajectory['pred_stress'][..., 0]
    metric_max = max(metric_max, float(np.max(metric)))

  metric_norm = colors.Normalize(vmin=0.0, vmax=metric_max)
  metric_mappable = cm.ScalarMappable(norm=metric_norm, cmap='inferno')
  metric_mappable.set_array([])
  label = {
      'position_error': 'Position Error',
      'stress_error': 'Stress Error',
      'pred_stress': 'Predicted Stress',
  }[FLAGS.color_by]
  fig.colorbar(metric_mappable, ax=ax_metric, fraction=0.046, pad=0.04,
               label=label)

  def animate(num):
    step = (num * skip) % num_steps
    traj = (num * skip) // num_steps
    bound = bounds[traj]
    faces = surface_cache[traj]
    gt_pos = rollout_data[traj]['gt_pos'][step]
    pred_pos = rollout_data[traj]['pred_pos'][step]

    if FLAGS.color_by == 'position_error':
      metric = np.linalg.norm(pred_pos - gt_pos, axis=-1)
      metric_title = 'Position Error Heatmap'
    elif FLAGS.color_by == 'stress_error':
      metric = np.abs(rollout_data[traj]['pred_stress'][step, :, 0] -
                      rollout_data[traj]['gt_stress'][step, :, 0])
      metric_title = 'Stress Error Heatmap'
    else:
      metric = rollout_data[traj]['pred_stress'][step, :, 0]
      metric_title = 'Predicted Stress Heatmap'

    _draw_surface(ax_gt, gt_pos, faces, bound,
                  'Ground Truth | Trajectory %d Step %d' % (traj, step))
    _draw_surface(ax_pred, pred_pos, faces, bound,
                  'Prediction | Trajectory %d Step %d' % (traj, step))
    _draw_surface(ax_metric, pred_pos, faces, bound, metric_title,
                  values=metric, norm=metric_norm)
    fig.suptitle('Deforming Plate Rollout Comparison', fontsize=14)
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
