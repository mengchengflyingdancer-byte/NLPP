# encoding:utf-8

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from problems.abstract import problem as problem_cls
from utils import registry
from utils.hparam import HParams
import tensorflow as tf
import json


def create_hparams(hparams_override, hparams_set, hparams_file, output_dir, data_dir):
    """
    #优先级 argv > FLAGS.hparams > FLAGS.hparams_file > FLAGS.hparams_set
    :return: hparams
    """
    hparams = registry.hparams(hparams_set)
    if hparams_file:
        if not tf.gfile.Exists(hparams_file):
            tf.logging.warn('hparams_file is not exists')
            raise NotImplementedError('hparams_file is not exists')
        hparams = create_hparams_from_json(hparams_file, hparams)
    if data_dir:
        hparams.add_hparam('data_dir', data_dir)
    if output_dir:
        hparams.add_hparam('output_dir', output_dir)
    if hparams_override:
        tf.logging.info('Overwrite hparams hparams_set %s by hparams_override %s', hparams_set, hparams_override)
        hparams = hparams.parse(hparams_override)
    return hparams



def create_hparams_from_json(json_path, old_hparams=None):
    tf.logging.info('Loading json file from json_path {}'.format(json_path))
    with tf.gfile.Open(json_path, 'r') as f:
        hparams_values = json.load(f)
        hparams = HParams(**hparams_values)
        '''
            1、重合的，且相同的
            2、重合的，value不同的
            3、hparams 有的，old_hparams没有的
            4、hparams 没有的，old_hparams 有的 (更新最后一条操作)
        '''
        if old_hparams:
            for key in sorted(old_hparams.values().keys()):
                old_value = getattr(old_hparams, key)
                if not hasattr(hparams, key):
                    tf.logging.info('key {} is old_hparams exists, hparams is not exists, update to hparams'.format(key))
                    setattr(hparams, key, old_value)
                    continue
                value = getattr(hparams, key)
                if value != old_value:
                    tf.logging.info('Overwrite key {}, use value {} instead of old value'.format(key, value, old_value))
        return hparams


def copy_hparams(hparams):
    hp_vals = hparams.values()
    new_hparams = HParams(**hp_vals)
    other_attrs = ['problem', 'problem_hparams']
    for attr in other_attrs:
        attr_val = getattr(hparams, attr, None)
        if attr_val is not None:
            setattr(hparams, attr, attr_val)
    return new_hparams




def add_problem_haprams(hparams, problem_name_or_instance):
    if isinstance(problem_name_or_instance, problem_cls):
        problem = problem_name_or_instance
    else:
        problem = registry.problem(problem_name_or_instance, hparams) # 实例化probelm
    # p_hparams = problem.update_hparams(hparams)