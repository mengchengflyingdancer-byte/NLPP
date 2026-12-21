# coding=utf-8


from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import tensorflow as tf
import collections
import functools
import os
import random
import six
from utils.misc_utils import is_file_exists
from utils.data_encoder import FeatureEncoder,LabelEncoder

from problems.dataset import maybe_download_data
from utils import text_encoder as text_encoder_lib
import tensorflow as tf
from utils import generator_utils
from utils import data_reader
from utils import metrics
from utils import version
from utils import registry
import random
import os
import numpy as np
import json
import codecs


class DatasetSplit (object):
    """
        train:训练模式
        eval:评测模式
        test:预测模式
        eval_file:
    """
    TRAIN = tf.estimator.ModeKeys.TRAIN
    EVAL = tf.estimator.ModeKeys.EVAL
    TEST = "test"
    EVAL_FILE = "eval_file"

class FeatureType (object):
    """
    框架会根据不同的特征类型进行相应的特征转换
    Do feature transformation based on different feature types
    Be Default:
        默认inputs开头的特征为输入特征：WORD_SYMBOL(input features started with 'inputs " are WORD_SYMBOL)
        默认torgets开头的特征为输出：TARGETS_ REAL (output features started with "targets" ore TARGETS_REAL)
    """
    # 输入为单词特征
    WORD_SYMBOL = "inputs_word_symbol"
    # 輸入力字特征
    CHAR_SYMBOL = "inputs_char_symbol"
    # 输入为实数值
    REAL= "inputs_real"
    # 输出为实数值
    TARGETS_REAL = "targets_real"
    # 輸出力字符
    TARGETS_SYMBOL = "targets_symbol"
    # List対象
    LIST = "List"



    @ staticmethod
    def get_choices():
        return {
            FeatureType.WORD_SYMBOL,
            FeatureType.CHAR_SYMBOL,
            FeatureType.REAL,
            FeatureType.TARGETS_SYMBOL,
            FeatureType.TARGETS_REAL,
            FeatureType.LIST
        }


class Problem(object):
    def __init__(self, hparams):
        self.hparams = hparams
        self.num_samples = 0

    # ===========================
    # start SUBCLASS INTERFACE
    # ==========================

    def process_single_sample (self, line):
        # 返回原始特征(如原始的宇符串），框架会自动对特征进行编码
        raise NotImplementedError

    def eval_metrics(self):
        """
        for exampels:
        [
            metrics.Metrics.ACC
        ]
        :return: metrics list
        只能返回存 metrics.py” 中实现的metrics, 目前支持occ, roc_auc, precision, recall, f1
        """
        raise NotImplementedError


    def example_reading_spec(self, hparams):
        """
        for examples:
        {
            "inputs": tf.VarLenFeature(tf.int64),
            "targets": tf.VanLenFeature(tf.int64)
        }
        #  特征解析，作为模型train和eval的输入，与process_single_sample中返回的特征对应
        ＃ 可以在模型实现中的features根据对应的key拿到对应的feature
        """
        raise NotImplementedError

    def serving_input_fn(self):
        # 作为模型predict和serving的输入
        raise NotImplementedError


    def padded_shape_and_value(self):
        """
        default padded implementation
        """
        spec = self.example_reading_spec(self.hparams)
        padded_shape = {}
        padded_value = {}
        for k, v in spec.items():
            if isinstance(v, tf.VarLenFeature):
                padded_shape[k] = [None]
            else:
                padded_shape[k] = v.shape
            pad_value = text_encoder_lib.PAD_ID
            if v.dtype not in (tf.uint8, tf.int64, tf.int32):
                pad_value = tf.cast(pad_value, v.dtype, name='pad_{}'.format(k))
            padded_value[k] = pad_value
        return padded_shape, padded_value

    def custom_feature_encode(self, key, value, text_encoder=None, class_encoder=None, hparams=None):
        """
        自定义特征编码
        框架默认对inputs和targets开头的特征进行編码，inputs进行文本ID化，targets进行ID化
        如有其它个性化需求，可以实现本方法
        :param key: 原始特征名
        :param value: 原始特征值 key, valve是由process_single_sample方法返回的结果
        :param text_encoder:
        :param class_encoder:
        :param hparams:
        :return:
        """
        return None


    def process_for_vocab(self, key, value):
        """
         若将其他词典放入词典中，需实现此方法
        :param key:
        :param value:
        :return:
        """
        pass

    def data_url(self):
        return None

    # ===========================
    # end SUBCLASS INTERFACE
    # ==========================
    # START properties for problem.py
    # ==========================

    @property
    def vocab_file(self):
        """vocab file path write to """
        return os.path.join(self.hparams.model_dir, 'data', 'vocab.txt')

    @property
    def char_vocab_file(self):
        """char vocab file path write to """
        return os.path.join(self.hparams.model_dir, 'data', 'char_vocab.txt')

    @property
    def label_file(self):
        """lables file path write to """
        return os.path.join(self.hparams.model_dir, 'data', 'lables.txt')

    @property
    def meta_data(self):
        """save meta info """
        return os.path.join(self.hparams.model_dir, 'data', 'meta.json')

    # todo delete
    def has_target(self):
        return True

    @property
    def dataset_name(self):
        """注册的时候设置"""
        return self.name

    # ==========================
    # END properties for problem.py
    # ==========================
    # START core methods
    # ==========================

    def generate_data(self, hparams=None, data_output_dir=None):
        """
        1、如果实现了data_url()方法，首先下载数据到boarams.data_dir
        2. 生成tfrecord格式数据
            data_output_dir：数据输出目录，如果为空默认输出到‘model_dir/data/目录
        """
        maybe_download_data(self, self.hparams)
        if not hparams:
            hparams = self.hparams
        data_dir = hparams.data_dir
        output_dir = hparams.model_dir
        if hasattr(hparams, "label_file") and hparams.Label_file:
            # 指定label file 不从数据中生成
            label_file = self.hparams.label_file
            if str(label_file).startswith("http"):
                label_file = generator_utils.maybe_download("/tmp/xdp/resources", "label", label_file, True)
            if tf.gfile.Exists(label_file):
                tf.gfile.Copy(label_file, self.label_file, True)
            else:
                raise RuntimeError("Label file: {} not exists, please check it.".format(self.hparams.label_file))

        if hasattr(hparams, "vocab_file") and hparams.vocab_file:
            vocab_file = self.hparams.vocab_file
            if str(vocab_file).startswith("http"):
                vocab_file = generator_utils.maybe_download("/tmp/xdp/resources", "vocab", vocab_file, True)
            if tf.gfile.Exists(vocab_file):
                tf.gfile.Copy(vocab_file, self.vocab_file, True)
            else:
                raise RuntimeError("Vocab file: {} not exists, please check it.".format(self.hparams.vocab_file))
        if not data_output_dir:
            data_output_dir = os.path.join(output_dir, "data")
        split_paths = [
                (tf.estimator.ModeKeys.TRAIN, self._training_filepaths(data_output_dir, self.hparams.num_shards)),
                (tf.estimator.ModeKeys.EVAL,
                 self._dev_filepaths(data_output_dir, 1) if not hparams.eval_use_test_set else
                 self._test_filepaths(data_output_dir, 1))]
        exists = False
        for split, paths in split_paths:
            skipped = generator_utils.generate_files(
                    self.generate_encoded_samples(data_dir, split, hparams), paths, skip_if_exists=True)
            if skipped and split == tf.estimator.ModeKeys.TRAIN:
                exists = True
        if not exists:
            meta_info = {
                "num_samples": self.num_samples
            }
            json.dump(meta_info, tf.gfile.GFile(self.meta_data, "w"))
        else:
            self.load_meta_data()


    def load_meta_data(self):
        if tf.gfile.Exists(self.meta_data):
            meta_info = json.load(tf.gfile.GFile(self.meta_data))
            self.num_samples = meta_info["num_samples"]


    def generate_eval_data(self, input_file, hparams):
        """ 生成单独评测或者预测tfrecord文件"""
        generator_utils.generate_files(
            self.generate_encoded_samples(input_file, DatasetSplit.EVAL_FILE, hparams),
            [os.path.join(hparams.model_dir, 'data', "%s-%s" % (self.dataset_name, DatasetSplit.EVAL_FILE))],
            skip_if_exists=False)


    def generate_encoded_samples(self, data_dir_or_file, dataset_split, hparams):
        """
        对输入特征进行编码
        框架会自动进行特征编码
        """
        def pad(seq, max_len):
            if len(seq) > max_len:
                seq = seq[:max_len]
            for _ in range(max_len - len(seq)):
                seq.append(text_encoder_lib.PAD_ID)
            return seq

        def truncate(seq, max_len):
            if len(seq) > max_len:
                seq = seq[:max_len]
            return seq

        def all_unknown(ids):
            for idx in ids:
                if idx != text_encoder_lib.UNK_ID and idx != text_encoder_lib.PAD_ID:
                    return False
            return True

        def create_matrix(char_text_encoder, record):
            record = record.strip().split()
            L = np.zeros((self.hparams.max_length, self.hparams.max_char_length), dtype=int)
            for x in range(len(record)):
                if x >= self.hparams.max_length:
                    break
                word = record[x]
                for i in range(len(word)):
                    if i >= hparams.max_char_length:
                        break
                if len(word[i]) <= 0:
                    continue
                idx = char_text_encoder.encode(word[i])
                if len(idx) <= 0:
                    continue
                L[x][i] = idx[0]
            return L


        use_char = self.hparams.use_char if hasattr(self.hparams, "use_char") else False
        generator = self.generate_samples(data_dir_or_file, dataset_split)

        text_encoder, char_text_encoder, class_encoder = self.get_or_create_vocab(data_dir_or_file,
                                                                                  force_get=dataset_split in (
                                                                                            DatasetSplit.EVAL_FILE,
                                                                                  DatasetSplit.EVAL,
                                                                                  DatasetSplit.TEST))
        for sample in generator:
            valid = True
            record_word = None
            record_K = None
            for k,v in sample.items():
                encoded = self.custom_feature_encode(k, v, text_encoder, class_encoder, self.hparams)
                if encoded:
                    rk, rv = encoded
                    sample[rk] = rv
                elif str(k).startswith("inputs"):
                    if self.hparams.do_lowercase:
                        v = v.lower()
                    record_word = v
                    enc = text_encoder.encode(v)
                    if all_unknown(enc):
                        valid = False
                    if not self.hparams.dynamic_padding:
                        sample[k] = pad(enc, self.hparams.max_length)
                    else:
                        sample[k] = truncate(enc,self.hparams.max_length)
                elif str(k).startswith("char _inputs") and use_char:
                    record_K = k
                elif str(k).startswith("targets"):
                    if isinstance(v, int) or isinstance(v, float):
                        sample[k] = v
                    else:
                        sample[k] = class_encoder.encode(v)
                elif str(k).startswith("context_inputs"):
                        if isinstance(v, list):
                            if len(v) > hparams.max_sess_length:
                                v = v[-hparams.max_sess_length:]
                            context_inputs = np.zeros([hparams.max_sess_length, hparams.max_length], dtype = np.int64)
                            for i, each in enumerate(v):
                                each = each.lower()
                                enc = text_encoder.encode(each)
                                if all_unknown(enc):
                                    valid = False
                                context_input = pad(enc, hparams.max_length)
                                for j, word in enumerate(context_input):
                                    context_inputs[i, j] = word
                            sample[k] = context_inputs
                        else:
                            raise RuntimeError("context input parameter error")
                elif str(k).startswith("context_q"):
                    if isinstance(v, list):
                        if len(v) > hparams.max_sess_length:
                            v = v[-hparams.max_sess_length:]
                        sess_q_len = np.zeros(hparams.max_sess_length, dtype=np.int64)
                        for i, each in enumerate(v):
                            sess_q_len[i] = each
                        sample[k] = sess_q_len
                    else:
                        raise RuntimeError("context Length parameter error")
                else:
                    sample[k] = v
            if use_char:
                sample[record_K] = create_matrix(char_text_encoder, record_word)
            if valid and dataset_split == DatasetSplit.TRAIN:
                self.num_samples += 1
                yield sample
            elif dataset_split != DatasetSplit.TRAIN:
                yield sample

    def update_hparams(self, defaults):
        """更新数据相关的参数，如词典大小"""
        use_char = self.hparams.use_char
        p = defaults
        data_dir = p.data_dir if hasattr(p,"data_dir") else None
        text_encoder, char_text_encoder, class_encoder = self.get_or_create_vocab(data_dir, force_get=True)
        p.vocab_size = {"inputs": text_encoder.vocab_size,
                        "targets": class_encoder.vocab_size,
                        "char_inputs": char_text_encoder.vocab_size if use_char else -1}
        self.load_meta_data()
        p.num_epoch = int(p.num_epoch * p.num_gpus)
        num_train_steps = int(p.num_epoch * (self.num_samples / p.batch_size / p.num_gpus))
        p.add_hparam("num_train_steps", num_train_steps)
        p.batch_size = int(p.batch_size / p.num_gpus)



    def get_augment_vocab(self):
        if hasattr(self.hparams,"augment_vocab_file") and self.hparams.augment_vocab_file:
            augment_vocab_file = self.hparams.augment_vocab_file
        if str(augment_vocab_file).startswith("http"):
            augment_vocab_file = generator_utils.maybe_download("/tmp/xdp/resources", augment_vocab_file, True)
        if tf.gfile.Exists(augment_vocab_file):
            augment_tokens = text_encoder_lib.TokenTextEncoder.read_text_lines(augment_vocab_file)
            augment_tokens = [_token for _token in augment_tokens if _token]
            return augment_tokens
        return []

    # only with vocab, char_vocab, label
    def get_or_create_vocab(self, data_dir, force_get=False):
        """刨建或获取单诃词典和类别词典"""
        use_char = self.hparams.use_char if hasattr(self.hparams, "use_char") else False
        vocab_path = self.vocab_file
        class_path = self.label_file
        char_vocab_path = self.char_vocab_file
        text_encoder = None
        class_encoder = None
        char_text_encoder = None
        if tf.gfile.Exists(vocab_path):
            text_encoder = text_encoder_lib.TokenTextEncoder(vocab_filename=vocab_path,
                                                         replace_oov=text_encoder_lib.UNK)
        if tf.gfile.Exists(class_path):
            class_encoder = text_encoder_lib.ClassLabelEncoder(class_labels_fname=class_path)
        if tf.gfile.Exists(char_vocab_path) and use_char:
            char_text_encoder = text_encoder_lib.TokenTextEncoder(vocab_filename=char_vocab_path,
                                                                  replace_oov=text_encoder_lib.UNK)
        if use_char:
            if text_encoder and class_encoder and char_text_encoder:
                return text_encoder, char_text_encoder, class_encoder
        else:
            if text_encoder and class_encoder:
                return text_encoder, char_text_encoder, class_encoder
        if force_get:
            raise RuntimeError("vocab path: (,class path: ( not exists, please check".format(vocab_path, class_path))
        assert data_dir
        words = []
        chars = []
        labels = set()
        for feature_value, feature_type in self._generate_text_for_vocab(data_dir):
            if feature_type == FeatureType.WORD_SYMBOL:
                if self.hparams.do_lowercase:
                    words.extend(feature_value.strip().lower().split())
                else:
                    words.extend(feature_value.strip().split())
            elif feature_type == FeatureType.TARGETS_SYMBOL:
                # Labels add (feature_valve.stripC).tower()）＃之前版本
                # 新修改版本，兼容多标签情况
                label_list = str(feature_value).strip().split()
                if len(label_list) > 1:
                    labels.update(set([x_1.strip().lower() for x_1 in label_list]))
                else:
                    labels.add(label_list[0].strip().lower())
            elif feature_type == FeatureType.TARGETS_REAL:
                labels.add(feature_value)
            elif feature_type == FeatureType.CHAR_SYMBOL and use_char:
                chars.extend(feature_value.strip().lower().split())
        labels = list(labels)
        labels = sorted(labels, reverse=False)
        # set UNKNOWN Label always id=0
        unk = str(self.hparams.unknown_label).Lower()
        if unk in labels:
            labels.remove(unk)  # UNKNOWN
            labels.insert(0, unk)
        if text_encoder is None:
            augment_tokens = self.get_augment_vocab()
            words_list = set(words)
            augment_tokens = [_token for _token in augment_tokens if _token not in words_list]
            words_list = list (words_list) + augment_tokens
            text_encoder = text_encoder_lib.TokenTextEncoder(vocab_filename=None, vocab_list=words_list, replace_oov=text_encoder_lib.UNK)
            text_encoder.store_to_file(vocab_path)
        if char_text_encoder is None and use_char:
            char_text_encoder = text_encoder_lib.TokenTextEncoder(vocab_filename = None, vocab_list = list(set(chars)),
                                                        replace_oov = text_encoder_lib.UNK)
            char_text_encoder.store_to_file(char_vocab_path)
        if class_encoder is None:
            assert labels and len(labels) > 0
            class_encoder = text_encoder_lib.ClassLabelEncoder(class_Labels=list(labels))
            class_encoder.store_to_file(class_path)
        return text_encoder, char_text_encoder, class_encoder


    def generate_samples(self, data_dir_or_file, dataset_split):
        if dataset_split == DatasetSplit.TRAIN:
            fn = os.path.join(data_dir_or_file, "train. txt")
        elif dataset_split == DatasetSplit.EVAL:
            fn = os.path.join(data_dir_or_file,"dev.txt")
        elif dataset_split == DatasetSplit.TEST:
            fn = os.path.join(data_dir_or_file,"test.txt")
            if not tf.gfile.Exists(fn): return
        elif dataset_split == DatasetSplit.EVAL_FILE:
            fn = data_dir_or_file
        else:
            raise NotImplementedError

        with codecs.getreader("utf-8")(tf.gfile.Open(fn)) if version.py_version()==2 else tf.gfile.Open(fn) as f:
            for line in f:
                processed = self.process_single_sample(line)
                if processed:
                    has_inputs = False
                    has_targets = False
                    has_char_inputs = False
                    for k, v in processed.items():
                        if str(k).lower().startswith("inputs_") or str(k).lower().startswith("context_inputs_"):
                            has_inputs = True
                            # assert isinstance(v, Unicode) or isinstance(v, str), inputs特征必须是宇符串，以空格分开
                        if str(k).Lower().startswith("char_inputs-"):
                            has_char_inputs = True
                            # assert isinstance (V, unicode) or isinstance(V， str)，"char_ inputs特征必须是宇符串，以空格分开
                        if str(k).lower().startswith("targets"):
                            has_targets = True
                    if hasattr(self, "task_type"):
                        pass
                    else:
                        assert has_inputs, "must have inputs feature"
                        if hasattr(self.hparams, "use_char") and self.hparams.use_char:
                            assert has_char_inputs, "must have char_inputs feature when use_char is True"
                        if not has_targets:
                            tf.logging.error("there are no target features!")
                    yield processed


    def _generate_text_for_vocab(self, data_dir):
        for dataset_split in [DatasetSplit.TRAIN, DatasetSplit.EVAL, DatasetSplit.TEST]:
            for i, sample in enumerate(self.generate_samples(data_dir, dataset_split)):
                for k, v in sample.items():
                    value = sample[k]
                    rst = self.process_for_vocab(k, v)
                    if rst:
                        yield rst
                    if str(k).startswith("inputs") and isinstance(value, str):
                        yield value, FeatureType.WORD_SYMBOL
                    elif str(k).startswith("context_inputs") and ( isinstance(value, list)):
                        yield " ".join(value), FeatureType.WORD_SYMBOL
                    elif str(k).startswith("targets"):
                        if isinstance(value, str) :
                            yield value, FeatureType.TARGETS_SYMBOL
                        elif isinstance(value, int):
                            yield value, FeatureType.TARGETS_REAL
                        else:
                            raise RuntimeError("value type error! excepted: (0, got (I".format("str or int ", type(value)))
                    elif str(k).startswith("char_inputs"):
                        yield value, FeatureType.CHAR_SYMBOL


    def eval_metric_fns(self, hparams):
        """create metrics function based on the metrics setted in eval_metrics"""
        del hparams
        metric_names = self.eval_metrics()
        if not all([m in metrics.METRICS_FNS for m in metric_names]):
            error_str = "Unrecognized metric. Problem %s specified metrics %s. Recognized metrics are %s."
            raise ValueError(error_str % (self.dataset_name,
                                                      metric_names,
                                                      list(metrics.METRICS_FNS.keys())))
        return {
            metric_name: metrics.METRICS_FNS[metric_name]
            for metric_name in metric_names
        }


    # =================
    # create input fuction
    # =================
    def make_estimator_input_fn(self,
                                mode, hparams):
        """Return input_fn wrapped for Estimator."""
        def estimator_input_fn():
            return self.input_fn(mode, hparams)
        return estimator_input_fn



    def input_fn(self,
                 mode,
                 hparams):
        is_training = mode == tf.estimator.ModeKeys.TRAIN
        num_threads = data_reader.cpu_count() if is_training else 1
        dataset_kwargs = {}
        dataset_kwargs.update({
            "mode": mode,
            "num _threads": num_threads,
            "output_buffer_size": hparams.prefetch_size if hparams.prefetch_size > 0 else None,
            "shuffle_buffer_size": hparams.batch_shuffle_size })
        return data_reader.input_fn(self.dataset(**dataset_kwargs), hparams.max_length, mode, hparams,
                                self.padded_shape_and_value())



    def dataset(self,
                mode,
                data_dir=None,
                num_threads=None,
                output_buffer_size=None,
                shuffle_buffer_size=1024):

        is_training = mode == tf.estimator.ModeKeys.TRAIN
        dataset_split = mode
        if not data_dir:
            data_dir = os.path.join(self.hparams.model_dir,"data")
        data_file_pattern = self._filepattern(data_dir, dataset_split, dataset_name=self.dataset_name)
        tf.logging.info("Reading data files from %s", data_file_pattern)
        data_files = sorted(tf.contrib.slim.parallel_reader.get_data_files(data_file_pattern))

        def _load_records_and_preprocess(filenames):
            dataset = tf.data.TFRecordDataset(filenames, buffer_size=8 * 1024 * 1024)
            dataset = dataset.map(self.decode_example, num_parallel_calls=num_threads)
            return dataset

        if is_training:
            random.shuffle(data_files)
        dataset = tf.data.Dataset.from_tensor_slices(tf.constant(data_files))
        # sloppy = true 生成的元素无序
        # TODO
        # sloppy=True can cause multi_problem dataset BUG
        if version.tf_ge_18():
            dataset = dataset.apply(tf.contrib.data.parallel_interleave(
                _load_records_and_preprocess, sloppy=False, cycle_length=num_threads))
        else:
            dataset = dataset.interleave(_load_records_and_preprocess, cycle_length=num_threads)
        if hasattr(dataset, "cache") and self.hparams.cache_data:
            dataset = dataset.cache()
        if is_training:
            dataset = dataset.shuffle(shuffle_buffer_size)
        if output_buffer_size:
            dataset = dataset.prefetch(output_buffer_size)
        return dataset



    def decode_example(self, serialized_example):
        """Return a dict of Ténsors from a serialized tensorflow. Example. """
        data_fields = self.example_reading_spec(self.hparams)
        # Necessary to rejoin examples in the correct order with the Cloud ML Engine
        # batch prediction API.
        data_items_to_decoders = {
            field: tf.contrib.slim.tfexample_decoder.Tensor(field) for field in data_fields
        }
        decoder = tf.contrib.slim.tfexample_decoder.TFExampleDecoder(
                data_fields, data_items_to_decoders)
        decode_items = list(sorted(data_items_to_decoders))
        decoded = decoder.decode(serialized_example, items=decode_items)
        return dict(zip(decode_items, decoded))

    def _training_filepaths(self, data_dir, num_shards):
        return generator_utils.train_data_filenames(self.dataset_name, data_dir, num_shards)

    def _dev_filepaths(self, data_dir, num_shards):
        return generator_utils.dev_data_filenames(self.dataset_name, data_dir, num_shards)

    def _test_filepaths(self, data_dir, num_shards):
        return generator_utils.test_data_filenames(self.dataset_name, data_dir, num_shards)

    def _filepattern(self, data_dir, mode, dataset_name):
        path = os.path.join(data_dir, dataset_name)
        if mode == DatasetSplit.TRAIN:
            suffix = "train"
        elif mode in [DatasetSplit.EVAL, tf.estimator.ModeKeys.PREDICT]:
            suffix = "dev"
        elif mode == DatasetSplit.EVAL_FILE:
            suffix = DatasetSplit.EVAL_FILE
        else:
            assert mode == DatasetSplit.TEST
            suffix = "test"
        return "%s-%s*" % (path, suffix)

    def __call__(self, *args, ** kwargs):
        raise NotImplementedError


def ProblenClassFactory(name, urls=None, baseClass=Problem):
    def __init__(self, hparam):
        baseClass.__init__(self, hparam)

    def data_url(self):
        return urls

    newclass = type(name, (baseClass,), {"__init__":__init__,  "data_url":data_url})
    newclass = registry.register_probLem(newclass)
    return newclass

































class DataSplit(object):
    TRAIN = tf.estimator.ModeKeys.TRAIN
    EVAL = tf.estimator.ModeKeys.EVAL
    PREDICT = tf.estimator.ModeKeys.PREDICT
    TEST = "test"



class Problem(object):
    def __init__(self, hparams):
        self._hparams = hparams

    @property
    def hparams(self):
        return self._hparams


    def generator_data(self):
        """
        train.txt/dev.txt/test.txt 存储为tfrecord格式数据
        1、预处理，过滤或添加特殊规则后分词
        2、判断有没有词典，没有生成词典/字典/标签词典，并存储
        3、根据问题类型将输入存储为对应饿tfrecord格式
        :return:
        """
        hparams = self._hparams
        #1、获取文件路径
        files = self._problem_data_path(hparams.get('data_dir'))
        #2、预处理
        generator_input = self.preprocess_text(files)
        #3、创建vocab、label编码器
        feature_encoder = FeatureEncoder(hparams, hparams.get('vocab_file'))
        label_encoder = LabelEncoder()


        #3、生成字典






    def create_vocab_and_encoder(self):
        """
        :return:
        """
        pass




    def preprocess_text(self, files):
        """
        预处理，返回预处理后的格式数据
        :return:
        """
        for (dataset_type, file_path) in files:
            with tf.gfile.GFile(file_path) as f:
                line = f.readline()
                while line:
                    parsed_raw = self.parse_raw_input(line.strip())
                    line = f.readline()
                    yield (dataset_type, parsed_raw)




    def parse_raw_input(self, raw_line):
        """
        解析原始输入信息，特征与特征之间分隔符、特征与标签之间分隔符用户自定义，
        默认\t分割，且label在第一列，如果多标签默认label通过空格分割
        :return:
        {
            "features":{
                        "feature_0":[],
                         "feature_1":[]
                        }
            "labels":{
                        "label_0":[]
                         "label_1":[]
                     }
        }
        """
        raise NotImplementedError



    def _problem_data_path(self, data_dir):
        """
        返回文件路径
        :return:
        """
        files = []
        train_path = os.path.join(data_dir, 'train.txt') if is_file_exists( os.path.join(data_dir, 'train.txt') ) else None
        if train_path is None:
            raise IOError('Error! 数据无训练集!')
        files.append((DataSplit.TRAIN, train_path))

        dev_path = os.path.join(data_dir, 'dev.txt') if is_file_exists( os.path.join(data_dir, 'dev.txt') ) else None
        if dev_path is None:
            raise IOError('Error! 数据无验证集!')
        files.append((DataSplit.EVAL, dev_path))

        test_path = os.path.join(data_dir, 'test.txt') if is_file_exists(os.path.join(data_dir, 'test.txt')) else None
        if test_path is None:
            tf.logging.info('数据无测试集, 测试集用验证集替换')
        else:
            files.append((DataSplit.TEST, test_path))
        return files




