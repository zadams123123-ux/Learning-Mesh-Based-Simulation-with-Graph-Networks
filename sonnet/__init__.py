"""Small Sonnet v1 compatibility layer for this MeshGraphNets reproduction.

It implements only the APIs used by the flag_simple code path:
AbstractModule, reuse_variables, Sequential, LayerNorm, and nets.MLP.
"""

import collections
import functools

import tensorflow.compat.v1 as tf


_NAME_COUNTERS = collections.defaultdict(int)


def _unique_name(name):
  index = _NAME_COUNTERS[name]
  _NAME_COUNTERS[name] += 1
  return name if index == 0 else '{}_{}'.format(name, index)


def reuse_variables(fn):
  """Compatibility decorator matching Sonnet v1's reuse_variables use here."""
  @functools.wraps(fn)
  def wrapper(self, *args, **kwargs):
    with tf.variable_scope(self.module_name, reuse=tf.AUTO_REUSE):
      return fn(self, *args, **kwargs)
  return wrapper


class AbstractModule(object):
  """Minimal replacement for snt.AbstractModule."""

  def __init__(self, name='AbstractModule'):
    self.module_name = _unique_name(name)

  def _enter_variable_scope(self):
    return tf.variable_scope(self.module_name, reuse=tf.AUTO_REUSE)

  def __call__(self, *args, **kwargs):
    with tf.variable_scope(self.module_name, reuse=tf.AUTO_REUSE):
      return self._build(*args, **kwargs)


class Sequential(AbstractModule):
  """Applies modules/functions in order."""

  def __init__(self, layers, name='Sequential'):
    super(Sequential, self).__init__(name=name)
    self._layers = layers

  def _build(self, inputs):
    out = inputs
    for layer in self._layers:
      out = layer(out)
    return out


class LayerNorm(AbstractModule):
  """Layer normalization over the last dimension."""

  def __init__(self, eps=1e-5, name='LayerNorm'):
    super(LayerNorm, self).__init__(name=name)
    self._eps = eps

  def _build(self, inputs):
    channels = inputs.shape.as_list()[-1]
    if channels is None:
      raise ValueError('LayerNorm requires a known last dimension')
    mean, variance = tf.nn.moments(inputs, axes=[-1], keepdims=True)
    scale = tf.get_variable('scale', shape=[channels],
                            initializer=tf.ones_initializer())
    offset = tf.get_variable('offset', shape=[channels],
                             initializer=tf.zeros_initializer())
    normalized = (inputs - mean) * tf.rsqrt(variance + self._eps)
    return normalized * scale + offset


class _MLP(AbstractModule):
  """Simple fully connected MLP compatible with snt.nets.MLP usage here."""

  def __init__(self, output_sizes, activate_final=False, name='MLP'):
    super(_MLP, self).__init__(name=name)
    self._output_sizes = output_sizes
    self._activate_final = activate_final

  def _build(self, inputs):
    out = inputs
    for index, width in enumerate(self._output_sizes):
      is_final = index == len(self._output_sizes) - 1
      activation = None if is_final and not self._activate_final else tf.nn.relu
      out = tf.layers.dense(
          out,
          width,
          activation=activation,
          name='linear_{}'.format(index),
          reuse=tf.AUTO_REUSE)
    return out


class _Nets(object):
  MLP = _MLP


nets = _Nets()
