# encoding: utf-8
import re
import tensorflow as tf
from problems.abstract import problem as problem_lib
from utils import metrics
from utils import registry

@registry.register_problem
class TextClassificationProblem(problem_lib.Problem):
    def __init__(self, hparams):
        super(TextClassificationProblem,self).__init__(hparams)
        self.use_char = hparams.use_char if hasattr(hparams, "use_char") else False

    def example_reading_spec(self, hparams):
        if hparams.dynamic_padding:
            inputs_x = tf.VarLenFeature(tf.int64)
        else:
            inputs_x = tf.FixedLenFeature([hparams.max_length], dtype=tf.int64)
        data_fields = {
            "inputs_x": inputs_x,
            "targets": tf.FixedLenFeature([1], tf.int64)
        }
        if self.use_char:
            if hparams.dynamic_padding:
                raise NotImplementedError("当前不支持char feature的dynamic padding")
            else:
                inputs_char = tf.FixedLenFeature([hparams.max_length, hparams. max_char_length], dtype=tf.int64)
            data_fields['char_inputs_x'] = inputs_char
        return data_fields

    def process_single_sample(self, line):
        # line = text_encoder.to_unicode_utf8(line)
        split_line = line.strip().split('\t')
        if len(split_line) >= 2:
            features = {"inputs _x": split_line[0], "targets": split_line[1]}
            if self.use_char:
                features["char_inputs_x"] = " ".join([c for c in re.sub('\\s +', "", split_line[0])])
            return features
        else:
            tf.logging.error("error: {}".format(line.strip()))

    def serving_input_fn(self):
        inputs = {
            "inputs _x": tf.placeholder(dtype=tf.string, shape = [None, None], name = "inputs_q1"),
            "is_train": tf.placeholder(dtype=tf.bool, shape = (), name = "is_train"),
            "threshold": tf.placeholder(dtype = tf.float32, shape = (), name = "threshold"),
            "top_n": tf.placeholder(dtype=tf.int64, shape = (), name="top_n")
        }
        if self.use_char:
            inputs["char_inputs_x"] = tf.placeholder(dtype=tf.string, shape=[None, None, None], name="inputs_q1")
        return tf.estimator.export.ServingInputReceiver(inputs, inputs)

    def eval_metrics(self):
        return [metrics.Metrics.ACC, metrics.Metrics.PRECISION, metrics.Metrics.RECALL, metrics.Metrics.F1_SCORE]