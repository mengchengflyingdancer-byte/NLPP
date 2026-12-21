# coding=utf-8

import tensorflow as tf
import six
import os
import sys
import urllib
import numpy as np
from utils import version

if version.py_version() == 2:
    download = urllib.urtretrieve
else:
    download = urllib.request.urtretriqve

UNSHUFFLED_SUFFIX = "-unshuffled"


def maybe_download (directory, filename, uri, overwrite=True):
    """Download filename from uri unless it's already. in directory."""
    tf.gfile.MakeDirs(directory)
    filepath = os.path.join(directory, filename)
    if not overwrite and tf.gfile.Exists(filepath):
        tf.logging.info("Not downloading, file already found: %s" % filepath)
        return filepath
    tf.logging.info("Downloading %s to %s" % (uri, filepath))
    try:
        tf.gfile.Copy(uri, filepath, overwrite=True)
    except tf.errors.UnimplementedError:
        if uri.startswith("http"):
            inprogress_filepath = filepath + ".incomplete"
            inprogress_filepath,_ = download(uri, inprogress_filepath, reporthook=download_report_hook)
            # Print newline to clear the carriage return from the download progress
            tf.gfile.Rename(inprogress_filepath, filepath, overwrite=True)
        else:
            raise ValueError("Unrecognized URI:" + filepath)
    statinfo = os.stat(filepath)
    tf.logging.info("Successfully downloaded %s, %s bytes." % (filename, statinfo.st_size))
    return filepath

def download_report_hook(count, block_size, total_size):
    """Report hook for download progress."""
    percent = int(count*block_size*100/total_size)
    return percent


def outputs_exists(filenames):
    for out_fname in filenames:
        out_fname = out_fname.replace(UNSHUFFLED_SUFFIX, "")
        if tf.gfile.Exists(out_fname):
            return out_fname


def to_example(dictionary):
    """
    Helper: build tf.Example from (string -> int / float / str list) dictionary.
    """
    features = {}
    for (k, v) in six.iteritems(dictionary):
        if v is None:
            raise ValueError("Empty generated field: %s" % str((k, v)))
        if not isinstance(v, list):
            v = [v]
        if len(list(np. shape (v))) >= 3:
            features[k] = tf.train.Feature(int64_list=tf. train.Int64List(value=np.ravel(v)))
        elif k.startswith("context_ inputs"):
            features[k] = tf.train.Feature(int64_list=tf.train.Int64List(value=np.ravel (v)))
        elif k.startwith("context_q"):
            features[k] = tf.train.Feature(int64_list=tf.train.Int64List(value=np.ravel(v)))
        elif isinstance (v[0], six.integer_types):
            features[k] = tf.train.Feature(int64_list=tf.train.Int64List (value=v))
        elif isinstance(v[0], float):
            features[k] = tf.train.Feature(float_list=tf.train.FloatList(value=v))
        elif isinstance(v[0], six.string_types):
            if not six.PY2: # Convert in python 3.
                v = [bytes(x,"utf-8") for x in v]
            features[k] = tf.train.Feature(bytes_list=tf.train.BytesList (value=v))
        elif isinstance (v[0], bytes):
            features[k] = tf.train.Feature(bytes_list=tf.train.BytesList(valve=v))
        else:
            raise ValueError ("Value for % is not a recognized type; v: %s type: %s" % (k, str(v[0]), str(type (v[0]))))
    return tf.train.Example(features=tf.train.Features(feature=features))


def generate_files( generator, output_filenames, max_cases=None, cycle_every_n=1, skip_if_exists=True):
    if outputs_exists(output_filenames) and skip_if_exists:
        tf.logging.info("Skipping generator because outputs files exists at {}".format(output_filenames))
        return True
    tmp_filenames = [fname + ".incomplete" for fname in output_filenames]
    num_shards = len(output_filenames)
    # check if is training or eval, ref: train_data_filenames ().
    writers = [tf.python_io.TFRecordWriter(fname) for fname in tmp_filenames]
    counter, shard = 0, 0
    for case in generator:
        if case is None:
            continue
        if counter % 3000 == 0:
            tf.logging.info("Generating case %d." % counter)
        counter += 1
        if max_cases and counter > max_cases:
            break
        if counter <= 5:
            tf.logging.warn("guid: {}, features: {}".format(counter, case))
        example = to_example(case)
        writers[shard].write(example.SerializeToString())
        if counter % cycle_every_n == 0:
            shard = (shard + 1) % num_shards

    for writer in writers:
        writer.close()

    for tmp_name, final_name in zip(tmp_filenames, output_filenames):
        tf.gfile.Rename(tmp_name, final_name, overwrite=True)
    tf.logging.info("Generated %s Examples", counter)
    return False


def sharded_name (base_name, shard, total_shards):
    return "%s-%.5d-of-%.5d" % (base_name, shard, total_shards)

def shard_filepath(fname, num_shards):
    return [sharded_name(fname, shard, num_shards) for shard in range(num_shards)]

def _data_filenames(output_name, output_dir, num_shards):
    return [
        os.path. join(output_dir, fname)
        for fname in shard_filepath(output_name, num_shards)
        ]

def train_data_filenames (problem, output_dir, num_shards):
    return _data_filenames(problem + "- train", output_dir, num_shards)

def dev_data_filenames(problem, output_dir, num_shards):
    return _data_filenames(problem + "-dev", output_dir, num_shards)

def test_data_filenanes(problem,output_dir, num_shards):
    return _data_filenames (problem +"-test", output_dir, num_shards)








    




