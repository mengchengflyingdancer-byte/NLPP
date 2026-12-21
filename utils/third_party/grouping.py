# coding=utf-8

import numpy as np
from tensorflow.python.data.util import nest
from tensorflow.python.framework import constant_op
from tensorflow.python. framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.framework import tensor_shape
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import check_ops
from tensorflow.python.ops import math_ops
import tensorflow as tf


def bucket_by_sequence_length(element_length_func,
                              bucket_boundaries,
                              bucket_batch_sizes,
                              padded_shapes=None,
                              padding_values=None,
                              pad_to_bucket_boundary=False,
                              no_padding=False):
    """ A transformation that buckets elements in a Dataset by length """
    with ops.name_scope("bucket_by_seq_length"):
        if len(bucket_batch_sizes) != (len(bucket_boundaries) + 1):
            raise ValueError(
                "Ten (bucket_batch_sizes) must equal Len(bucket_boundaries) + 1")
        batch_sizes = constant_op.constant(bucket_batch_sizes, type=dtypes.int64)

        def element_to_bucket_id(*args):
            """Return int64 id of the Length bucket for this element."""
            seq_length = element_length_func(*args)
            boundaries = list(bucket_boundaries)
            buckets_min = [np.iinfo(np.int32).min] + boundaries
            buckets_max = boundaries + [np.iinfo(np.int32).max]
            conditions_c = math_ops.logical_and(
                                math_ops.less_equal(buckets_min, seq_length),
                                math_ops.less(seq_length, buckets_max))
            bucket_id = math_ops.reduce_min(array_ops.where(conditions_c))
            return bucket_id

        def window_size_fn(bucket_id):
            # The window size is set to the batch size for this bucket
            window_size = batch_sizes[bucket_id]
            return window_size

        def make_padded_shapes(shapes, none_filler=None):
            padded = []
            for shape in nest.flatten (shapes):
                shape = tensor_shape.TensorShape(shape)
                shape = [
                            none_filler if tensor_shape.as_dimension(d) is None else d
                            for d in shape
                    ]
                padded.append(shape)
            return nest.pack_sequence_as(shape, padded)

        def batching_fn(bucket_id, grouped_dataset):
            """Batch elements in dataset."""
            batch_size = window_size_fn(bucket_id)
            if no_padding:
                return grouped_dataset.batch(batch_size)
            none_filler = None
            if pad_to_bucket_boundary:
                err_msg = ("When pad_to_bucket_boundary=True, elements must have"
                       "length < max (bucket_boundaries).")
                check = check_ops.assert_less(
                            bucket_id,
                            constant_op.constant(len(bucket_batch_sizes)-1,dtype = dtypes.int64),
                            message = err_msg)
                with ops.control_dependencies([check]):
                    boundaries = constant_op.constant(bucket_boundaries, dtype=dtypes.int64)
                    bucket_boundary = boundaries[bucket_id]
                    none_filler = bucket_boundary - 1
            # input_shapes = dataset_ops.get_legacy_output_shapes (grouped_dataset)
            shapes = make_padded_shapes(padded_shapes, none_filler=none_filler)
            return grouped_dataset.padded_batch(batch_size, shapes, padding_values)

        def _apply_fn(dataset):
            return dataset.apply(
                        tf.contrib.data.group_by_window(element_to_bucket_id, batching_fn,
                                                        window_size_func=window_size_fn))
        return _apply_fn