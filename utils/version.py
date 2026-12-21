# coding=utf-8

import sys
import tensorflow as tf


def py_version():
    return sys.version_info.major

def tf_version():
    return tf.VERSION


def tf_ge_18():
    vs = [int(t) for t in tf_version().split('.')[:2]]
    if vs[0] > 1:
        return True
    elif vs[0] == 1 and vs[1] >= 0:
        return True
    else:
        return False

def tf_eq_18():
    vs = [int(t) for t in tf_version().split('.')[:2]]
    if vs[0] == 1 and vs[1] == 8:
        return True
    else:
        return False

def tf_eq_14():
    vs = [int(t) for t in tf_version().split('.')[:2]]
    if vs[0] == 1 and vs[1] == 4:
        return True
    else:
        return False
