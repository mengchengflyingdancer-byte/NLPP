# encoding:utf-8

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from utils.hparams_lib import add_problem_haprams
import tensorflow as tf


def create_experiment_fn():
    def experiment_fn(run_config, hparams):
        return _create_experiment_fn(run_config, hparams)
    return experiment_fn




def _create_experiment_fn(run_config, hparams):
    #1、updata Hparams,problem中的超参数也需要更新
    add_problem_haprams(hparams, hparams.problem)
    #2、创建estimator
    


    return