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
"""Train and evaluate MeshGraphNets on deforming_plate."""

import pickle
import random

from absl import app
from absl import flags
from absl import logging
import numpy as np
import tensorflow.compat.v1 as tf

from meshgraphnets import core_model
from meshgraphnets import dataset
from meshgraphnets import deforming_plate_eval
from meshgraphnets import deforming_plate_model


FLAGS = flags.FLAGS
flags.DEFINE_enum('mode', 'train', ['train', 'eval'],
                  'Train the deforming plate model, or run rollout eval.')
flags.DEFINE_string('checkpoint_dir', None, 'Directory to save checkpoints.')
flags.DEFINE_string('dataset_dir', None,
                    'Directory containing deforming_plate tfrecord files.')
flags.DEFINE_string('rollout_path', None,
                    'Pickle file where eval trajectories are saved.')
flags.DEFINE_enum('rollout_split', 'valid', ['train', 'test', 'valid'],
                  'Dataset split to use for rollouts.')
flags.DEFINE_integer('num_rollouts', 10, 'Number of rollout trajectories.')
flags.DEFINE_integer('num_training_steps', int(10e6), 'Number of train steps.')
flags.DEFINE_integer('seed', 0, 'Random seed for NumPy/Python/TensorFlow.')


PARAMS = dict(
    noise=0.003,
    gamma=0.1,
    field='world_pos',
    output_size=4,
)


def _require_flags():
  if FLAGS.checkpoint_dir is None:
    raise ValueError('--checkpoint_dir is required')
  if FLAGS.dataset_dir is None:
    raise ValueError('--dataset_dir is required')
  if FLAGS.mode == 'eval' and FLAGS.rollout_path is None:
    raise ValueError('--rollout_path is required in eval mode')


def _load_training_dataset():
  ds = dataset.load_dataset(FLAGS.dataset_dir, 'train')
  ds = dataset.add_targets(ds, ['world_pos', 'stress'], add_history=True)
  ds = dataset.split_and_preprocess(
      ds,
      noise_field=PARAMS['field'],
      noise_scale=PARAMS['noise'],
      noise_gamma=PARAMS['gamma'])
  return ds


def learner(model):
  """Run a training job."""
  inputs = tf.data.make_one_shot_iterator(_load_training_dataset()).get_next()

  loss_op = model.loss(inputs)
  global_step = tf.train.create_global_step()
  lr = tf.train.exponential_decay(learning_rate=1e-4,
                                  global_step=global_step,
                                  decay_steps=int(5e6),
                                  decay_rate=0.1) + 1e-6
  optimizer = tf.train.AdamOptimizer(learning_rate=lr)
  train_op = optimizer.minimize(loss_op, global_step=global_step)

  train_op = tf.cond(tf.less(global_step, 1000),
                     lambda: tf.group(tf.assign_add(global_step, 1)),
                     lambda: tf.group(train_op))

  with tf.train.MonitoredTrainingSession(
      hooks=[tf.train.StopAtStepHook(last_step=FLAGS.num_training_steps)],
      checkpoint_dir=FLAGS.checkpoint_dir,
      save_checkpoint_secs=600) as sess:
    while not sess.should_stop():
      _, step, loss = sess.run([train_op, global_step, loss_op])
      if step % 1000 == 0:
        logging.info('Step %d: Loss %g', step, loss)
    logging.info('Training complete.')


def evaluator(model):
  """Run deforming plate rollout evaluation."""
  ds = dataset.load_dataset(FLAGS.dataset_dir, FLAGS.rollout_split)
  ds = dataset.add_targets(ds, ['world_pos', 'stress'], add_history=True)
  inputs = tf.data.make_one_shot_iterator(ds).get_next()
  scalar_op, traj_ops = deforming_plate_eval.evaluate(model, inputs)
  tf.train.create_global_step()

  with tf.train.MonitoredTrainingSession(
      checkpoint_dir=FLAGS.checkpoint_dir,
      save_checkpoint_secs=None,
      save_checkpoint_steps=None) as sess:
    trajectories = []
    scalars = []
    for traj_idx in range(FLAGS.num_rollouts):
      logging.info('Rollout trajectory %d', traj_idx)
      scalar_data, traj_data = sess.run([scalar_op, traj_ops])
      trajectories.append(traj_data)
      scalars.append(scalar_data)
    for key in scalars[0]:
      logging.info('%s: %g', key, np.mean([x[key] for x in scalars]))
    with open(FLAGS.rollout_path, 'wb') as fp:
      pickle.dump(trajectories, fp)


def main(argv):
  del argv
  _require_flags()
  tf.disable_v2_behavior()
  tf.enable_resource_variables()
  random.seed(FLAGS.seed)
  np.random.seed(FLAGS.seed)
  tf.set_random_seed(FLAGS.seed)

  learned_model = core_model.EncodeProcessDecode(
      output_size=PARAMS['output_size'],
      latent_size=128,
      num_layers=2,
      message_passing_steps=15)
  model = deforming_plate_model.Model(learned_model)
  if FLAGS.mode == 'train':
    learner(model)
  elif FLAGS.mode == 'eval':
    evaluator(model)


if __name__ == '__main__':
  app.run(main)
