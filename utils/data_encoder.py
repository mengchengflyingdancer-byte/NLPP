# coding=utf-8


from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import tensorflow as tf







class DataEncoder(object):
    PAD = "PAD"
    UNK = "UNK"
    PAD_ID = 0
    UNK_ID = 1






def load_vocab_file(file_path):
    """
    装在词典
    :param file_path:
    :return:
    """
    vocab_list = []
    with tf.gfile.GFile(file_path) as f:
        lines = f.readlines()
        for line in lines:
            if line is not None and len(line) > 0:
                vocab_list.append(line.strip())
        print('load词典 {} done! {} 行'.format(file_path, len(vocab_list)))
        vocab_list.remove(DataEncoder.PAD)
        vocab_list.remove(DataEncoder.UNK)
    return vocab_list


def load_label_file(file_path):
    """
    装在词典
    :param file_path:
    :return:
    """
    label_list = []
    with tf.gfile.GFile(file_path) as f:
        lines = f.readlines()
        for line in lines:
            if line is not None and len(line) > 0:
                label_list.append(line.strip())
        print('load词典 {} done! {} 行'.format(file_path, len(label_list)))
    return label_list





class FeatureEncoder(object):
    def __init__(self, params, vocab_file=None):
        self._params = params
        self._vocab = load_vocab_file(vocab_file) if vocab_file is not None else None




    pass



class LabelEncoder(object):
    def __init__(self, params, label_file=None):
        self._params = params
        self._label_vocab = load_label_file(label_file) if label_file is not None else None

    pass


