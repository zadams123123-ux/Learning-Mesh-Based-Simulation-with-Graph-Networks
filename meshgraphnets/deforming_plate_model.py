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
"""Model for the deforming_plate dataset."""

import sonnet as snt
import tensorflow.compat.v1 as tf

from meshgraphnets import common
from meshgraphnets import core_model
from meshgraphnets import normalization


class Model(snt.AbstractModule):
  """MeshGraphNets model for a deforming 3D plate.

  The model predicts per-node position acceleration and stress increment.
  """

  def __init__(self, learned_model, name='DeformingPlateModel'):
    super(Model, self).__init__(name=name)
    with self._enter_variable_scope():
      self._learned_model = learned_model
      self._output_normalizer = normalization.Normalizer(
          size=4, name='output_normalizer')
      self._node_normalizer = normalization.Normalizer(
          size=3+1+common.NodeType.SIZE, name='node_normalizer')
      self._edge_normalizer = normalization.Normalizer(
          size=8, name='edge_normalizer')

  def _build_graph(self, inputs, is_training):
    """Builds graph inputs from a single simulation frame."""
    velocity = inputs['world_pos'] - inputs['prev|world_pos']
    stress = inputs['stress']
    node_type = tf.one_hot(inputs['node_type'][:, 0], common.NodeType.SIZE)
    node_features = tf.concat([velocity, stress, node_type], axis=-1)

    senders, receivers = common.tetrahedra_to_edges(inputs['cells'])
    relative_world_pos = (tf.gather(inputs['world_pos'], senders) -
                          tf.gather(inputs['world_pos'], receivers))
    relative_mesh_pos = (tf.gather(inputs['mesh_pos'], senders) -
                         tf.gather(inputs['mesh_pos'], receivers))
    edge_features = tf.concat([
        relative_world_pos,
        tf.norm(relative_world_pos, axis=-1, keepdims=True),
        relative_mesh_pos,
        tf.norm(relative_mesh_pos, axis=-1, keepdims=True)], axis=-1)

    mesh_edges = core_model.EdgeSet(
        name='mesh_edges',
        features=self._edge_normalizer(edge_features, is_training),
        receivers=receivers,
        senders=senders)
    return core_model.MultiGraph(
        node_features=self._node_normalizer(node_features, is_training),
        edge_sets=[mesh_edges])

  def _build(self, inputs):
    graph = self._build_graph(inputs, is_training=False)
    per_node_network_output = self._learned_model(graph)
    next_position, next_stress = self._update(inputs, per_node_network_output)
    return {'world_pos': next_position, 'stress': next_stress}

  @snt.reuse_variables
  def loss(self, inputs):
    """L2 loss on normalized acceleration and stress increment."""
    graph = self._build_graph(inputs, is_training=True)
    network_output = self._learned_model(graph)

    cur_position = inputs['world_pos']
    prev_position = inputs['prev|world_pos']
    target_position = inputs['target|world_pos']
    target_acceleration = target_position - 2*cur_position + prev_position

    cur_stress = inputs['stress']
    target_stress = inputs['target|stress']
    target_stress_delta = target_stress - cur_stress

    target = tf.concat([target_acceleration, target_stress_delta], axis=-1)
    target_normalized = self._output_normalizer(target)

    loss_mask = tf.equal(inputs['node_type'][:, 0], common.NodeType.NORMAL)
    error = tf.reduce_sum((target_normalized - network_output)**2, axis=1)
    return tf.reduce_mean(error[loss_mask])

  def _update(self, inputs, per_node_network_output):
    """Integrates position and stress one step forward."""
    output = self._output_normalizer.inverse(per_node_network_output)
    acceleration = output[:, :3]
    stress_delta = output[:, 3:4]

    cur_position = inputs['world_pos']
    prev_position = inputs['prev|world_pos']
    next_position = 2*cur_position + acceleration - prev_position
    next_stress = inputs['stress'] + stress_delta
    return next_position, next_stress
