# coding=utf-8

import os
import tensorflow as tf
from utils import generator_utils
from utils import misc_utils

TMP_DIR = "/tmp/xdp/problem"

def maybe_download_data(cls, hparams):
    try:
        if not cls.data_url():
            return
    except Exception as e:
        return
    data_dir = None
    if hasattr (hparams, "data_dir"):
        data_dir = hparams.data_dir
    data_dir = generate_data(misc_utils.camelcase_to_snakecase(cls.__class__.__name__), data_dir, cls_data_url(), use_cached=True)
    if hasattr (hparams, "data_dir"):
        hparams.data_dir = data_dir
    else:
        hparams.add_hparam("data_dir", data_dir)


def generate_data(problem_name, data_dir, data_urls, use_cached=True):
    """download new data or validate existed cached data"""
    setted_data_dir = data_dir
    if exists(setted_data_dir):
        setted_data_dir = None
    cache_dir = os.path.join(TMP_DIR, problem_name)
    search_urls = [setted_data_dir, cache_dir]
    data_path = get_data_path(search_urls)
    downloaded_to_dir = setted_data_dir or cache_dir
    if not use_cached or data_path is None:
        for key, url in data_urls.items():
            generator_utils.maybe_download(downloaded_to_dir, key + 'txt', url, not use_cached)
            tf.logging.warn("download data to {}".format(downloaded_to_dir))
    else:
        tf.logging.warn("Use cache data for {} data_path: {}".format(problem_name, data_path))
    return downloaded_to_dir


def exists(data_dir):
    return data_dir is not None and tf.gfile.Exists(os.path.join(data_dir, "train.txt")) and tf.gfile.Exists(
             os.path.join(data_dir, "dev.txt"))

def get_data_path(search_path_list):
    for p in search_path_list:
        if p is not None and tf.gfile.Exists(os.path.join(p, "train.txt")) and tf.gfile.Exists(os.path.join(p, "dev.txt")):
            return p
    return None