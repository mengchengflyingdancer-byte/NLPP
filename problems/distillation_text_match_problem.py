# encoding: utf-8
import re
import tensorflow as tf
from problems.abstract import problem as problem_lib
from utils import metrics
from utils import registry
from utils.bert.tokenization import BpeTokenizer

@registry.register_problem
class DistillationTextMatchProblem(problem_lib.Problem):
    def __init__(self, hparams):
        super(DistillationTextMatchProblem, self).__init__(hparams)
        if str(self.hparams.tokenizer).lower() == "bpe":
            assert self.hparams.bpe_code and tf.gfile.Exists(self.hparams.bpe_code)
            assert hasattr(self.hparams, "vocab_file") and self.hparams.vocab_file and tf.gfile.Exists(
                    self.hparams .vocab_file)
            self.tokenizer = BpeTokenizer(vocab_file_path=self.hparams.vocab_file,bpe_code=self.hparams.bpe_code)

    def example_reading_spec(self, hparams):
        if not hparams.dynamic_padding:
            data_fields = {
                "inputs_q1": tf.FixedLenFeature ([hparams.max_length], tf.int64),
                "inputs_q2": tf.FixedLenFeature([hparams.max_length], tf.int64),
                "q1_len": tf.FixedLenFeature ([1], tf.int64),
                "q2_len": tf.FixedLenFeature ([1], tf.int64),
                "logits": tf.FixedLenFeature([2], dtype=tf.float32),
                "targets": tf.FixedLenFeature ([1], tf.int64)
            }
        else:
            data_fields = {
                "inputs_q1": tf. VarLenFeature(tf.int64),
                "inputs_q2": tf.VarLenFeature(tf.int64),
                "q1_len": tf.FixedLenFeature ([1], tf.int64),
                "q2_len": tf.FixedLenFeature ([1], tf.int64),
                "logits": tf.FixedLenFeature([2], dtype=tf.float32),
                "targets": tf.FixedLenFeature ([1], tf.int64)
            }
        return data_fields

    def process_single_sample(self, line):
        split_line = line.strip().split('\t')
        if len(split_line) == 4:
            q1, q2, l, logits = split_line
            if str(self.hparams.tokenizer).lower() == "bpe":
                q1 = " ".join(self.tokenizer.tokenize(q1))
                q2 = " ".join(self.tokenizer.tokenize(q2))
            logits = list(map(float, logits.strip('[]').split(',')))
            return {
                    "inputs_q1": q1,
                    "q1_len": len(q1.split()),
                    "inputs_q2": q2,
                    "q2_len": len(q2.split()),
                    "logits": logits,
                    "targets": int(1)
                }
        elif len(split_line) == 5:
            q1, q2, l, language_id, logits = split_line
            if str(self.hparams.tokenizer).lower() == "bpe":
                q1 = " ".join(self.tokenizer.tokenize(q1))
                q2 = " ".join(self.tokenizer.tokenize(q2))
            logits = list(map(float, logits.strip('[]').split(',')))
            return {
                    "inputs_q1": q1,
                    "q1_len": len(q1.split()),
                    "inputs-q2": q2,
                    "q2_ten": len(q2.split()),
                    "logits": logits,
                     "targets": int(l)
            }
        else:
            tf.logging.error("error data format: {}".format(line.strip()))


    def serving_input_fn(self):
        inputs = {
            "inputs_q1": tf.placeholder(dtype=tf.string, shape=[None, None], name="inputs_q1"),
            "inputs_q2": tf.placeholder(type=tf.string, shape=[None, None], name="inputs_q2"),
            "q1_len": tf.placeholder(dtype=tf.int32, shape = [None], name = "q1_len"),
            "q2_len": tf.placeholder(dtype=tf.int32, shape=[None], name="q2_len")
        }
        return tf.estimator.export.ServingInputReceiver(inputs, inputs)

    def eval_netrics(self):
        return [metrics.Metrics.ROC_AUC]
