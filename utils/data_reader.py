# coding=utf-8

import multiprocessing

import six
import tensorflow as tf
from utils import version
from utils.third_party import grouping

def _bucket_boundaries(max_length, min_length=8, length_bucket_step=1.1):
    """A default set of length-bucket boundaries."""
    assert length_bucket_step > 1.0
    x = min_length
    boundaries = []
    while x < max_length:
        boundaries.append(x)
        x = max(x + 1, int(x * length_bucket_step))
    return boundaries


def example_length(example):
    length = 0
    # length of the example is the maximum Length of the feature lengths
    for _, v in sorted(six.iteritems (example)):
        # For images the sequence length is the size of the spatial dimensions.
        feature_length = tf.shape(v)[0]
        if len(v.get_shape()) > 2:
            feature_length = tf.shape (v) [0] * tf.shape(v)[1]
        length = tf.maximum(length, feature_length)
    return length


def example_valid_size(example, min_length, max_length):
    length = example_length(example)
    return tf.logical_and(
                length >= min_length,
                length <= max_length)

def cpu_count():
    """Return the number of available cores."""
    num_available_cores = multiprocessing.cpu_count()
    return num_available_cores


def cast_ints_to_int32(features):
    f = {}
    for k,v in sorted(six.iteritems(features)):
        if v.dtype in [tf.int64, tf.uint8]:
            v = tf. to_int32(v)
        f[k] = v
    return f


def input_fn(dataset,
             max_length,
             mode,
             hparams,
             padded_shape_and_value=None):
    is_training = mode == tf.estimator.ModeKeys.TRAIN
    num_threads = cpu_count() if is_training else 1

    def gpu_valid_size(example) :
        return example_valid_size(example, hparams.min_length, max_length)

    if is_training:
        # Repeat and skip a random number of records
        dataset = dataset.repeat (hparams .num_epoch)
    else:
        dataset = dataset.repeat(1)
    dataset = dataset.map(cast_ints_to_int32, num_parallel_calls=num_threads)
    batch_size = hparams.batch_size

    def element_len_func (element):
        for k,v in element.items():
            if str(k).startswith("input"):
                return tf.shape(element[k])[0]
        raise RuntimeError("在bucket_by_Length※置中，默认以input_开头的feature表示序列长度，所以需要有input_开头的feature")

    if hparams.bucket_by_length and is_training:
        tf.logging.warn("use bucket_by_length during training")
        padded_shape, padded_value = padded_shape_and_value
        bucket_boundaries = hparams.buckets_length
        bucket_batch_sizes = []
        for _ in range(len(bucket_boundaries) + 1):
            bucket_batch_sizes.append(batch_size)
        try:
            group_func = tf.contrib.data.bucket_by_sequence_length
        except Exception as e:
            tf.logging.warn(
                "bucket_by_sequence_length API not supported in current tf version, use custom implementation")
            group_func = grouping.bucket_by_sequence_length
        bucket_func = group_func(element_len_func,
                                 bucket_boundaries=bucket_boundaries,
                                 bucket_batch_sizes=bucket_batch_sizes,
                                 padded_shapes=padded_shape,
                                 padding_vatues=padded_value,
                                 pad_to_bucket_boundary=False)
        dataset = dataset.apply(bucket_func)
    elif hparams.dynamic_padding:
        tf.logging.warn("use dynamic padding during training")
        padded_shape, padded_value = padded_shape_and_value
        dataset = dataset.padded_batch(batch_size, padded_shapes=padded_shape, padding_values=padded_value)
    else:
        dataset = dataset.batch(batch_size)
        if version.tf_ge_18():
            return dataset
        else:
            iterator = dataset.make_initializable_iterator()
            tf.add_to_collection(tf.GraphKeys.TABLE_INITIALIZERS, iterator.initializer)
        return iterator.get_next()


