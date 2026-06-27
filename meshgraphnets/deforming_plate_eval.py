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
"""Evaluation utilities for deforming_plate rollouts."""

import tensorflow.compat.v1 as tf

from meshgraphnets.common import NodeType


def _rollout(model, initial_state, num_steps):
  """Rolls out predicted position and stress trajectories."""
  mask = tf.equal(initial_state['node_type'][:, 0], NodeType.NORMAL)
  stress_mask = tf.expand_dims(mask, axis=-1)

  def step_fn(step, prev_pos, cur_pos, cur_stress, pos_traj, stress_traj):
    prediction = model({**initial_state,
                        'prev|world_pos': prev_pos,
                        'world_pos': cur_pos,
                        'stress': cur_stress})
    next_pos = tf.where(mask, prediction['world_pos'], cur_pos)
    next_stress = tf.where(stress_mask, prediction['stress'], cur_stress)
    pos_traj = pos_traj.write(step, cur_pos)
    stress_traj = stress_traj.write(step, cur_stress)
    return step+1, cur_pos, next_pos, next_stress, pos_traj, stress_traj

  _, _, _, _, position_output, stress_output = tf.while_loop(
      cond=lambda step, last, cur, stress, pos, stress_traj:
      tf.less(step, num_steps),
      body=step_fn,
      loop_vars=(0,
                 initial_state['prev|world_pos'],
                 initial_state['world_pos'],
                 initial_state['stress'],
                 tf.TensorArray(tf.float32, num_steps),
                 tf.TensorArray(tf.float32, num_steps)),
      parallel_iterations=1)
  return position_output.stack(), stress_output.stack()


def evaluate(model, inputs):
  """Performs rollouts and creates position/stress metrics."""
  initial_state = {k: v[0] for k, v in inputs.items()}
  num_steps = inputs['cells'].shape[0]
  pred_pos, pred_stress = _rollout(model, initial_state, num_steps)

  pos_error = tf.reduce_mean((pred_pos - inputs['world_pos'])**2, axis=-1)
  stress_error = tf.reduce_mean((pred_stress - inputs['stress'])**2, axis=-1)
  horizons = [1, 10, 20, 50, 100, 200]
  scalars = {
      'mse_pos_%d_steps' % horizon:
      tf.reduce_mean(pos_error[1:horizon+1])
      for horizon in horizons}
  scalars.update({
      'mse_stress_%d_steps' % horizon:
      tf.reduce_mean(stress_error[1:horizon+1])
      for horizon in horizons})

  traj_ops = {
      'cells': inputs['cells'],
      'mesh_pos': inputs['mesh_pos'],
      'gt_pos': inputs['world_pos'],
      'pred_pos': pred_pos,
      'gt_stress': inputs['stress'],
      'pred_stress': pred_stress,
  }
  return scalars, traj_ops
