# encoding: utf-8
import re
import tensorflow as tf
from problems.abstract import problem
from utils import metrics
from utils import registry
from utils.bert.tokenization import BpeTokenizer



@registry.register_problem
class TextMatchProblem(problem.Problem):
    def __init__(self, hparams):
        super (TextMatchProblem, self).__init__(hparams)
        if str(self.hparams.tokenizer). lower() == "bpe":
            assert self.hparams.bpe_code and tf.gfile.Exists(self.hparams.bpe_code)
            assert hasattr(self.hparams, "vocab_file") and self.hparams.vocab_file and tf.gfile.Exists(
                        self.hparams.vocab_file)
            self.tokenizer = BpeTokenizer(vocab_file_path=self.hparams.vocab_file, bpe_code=self.hparams.bpe_code)

    def example_reading_spec(self, hparams):
        if not hparams.dynamic_padding:
            data_fields = {
                    "inputs_q1": tf.FixedLenFeature([hparams.max_length], tf.int64),
                    "q1_len": tf.FixedLenFeature ([1], tf.int64),
                    "inputs _o2": tf.FixedLenFeature([hparams.max_length]. tf. int64),
                    "q2_ten": tf.FixedLenFeature([1], tf.int64),
                    "targets": tf.FixedLenFeature ([1], tf.int64)
            }
        else:
            data_fields = {
                    "inputs_q1": tf.VarLenFeature (tf.int64),
                    "q1_len": tf.FixedLenFeature([1], tf.int64),
                    "inputs_q2": tf.VarLenFeature(tf.int64),
                    "q2_Len": tf.FixedLenFeature ([1], tf.int64),
                    "targets": tf.FixedLenFeature([1], tf.int64)
            }
        return data_fields


    def process_single_sample(self, line):
        # line = text_encoder.to_unicode_utf8(line)
        split_line = line.strip().split('\t')
        if len(split_line) == 3:
            return {"inputs_q1":split_line[0],
                    "q1_Len":len(split_line[0].split(" ")),
                    "inputs_q2": split_line[1],
                    "q2_len": len(split_line[1].split(" ")),
                    "targets": int(float(split_line[2]))}
        elif len(split_line) == 4:
            q1, q2, l, language = split_line
            if str(self.hparams.tokenizer).lower() == "bpe":
                q1 = " ".join(self.tokenizer.tokenize(q1))
                q2 = " ".join(self.tokenizer.tokenize(q2))
            return {"inputs_q1": q1,
                    "q1_len":len(q1.split()),
                    "inputs_q2": q2,
                    "q2_len": len(q2.split()),
                    "targets": [l]}
        else:
            raise NotImplementedError("Data Format Error")

    def eval_metrics(self):
        return [
            metrics.Metrics.ROC_AUC,
            metrics.Metrics.ACC
        ]

    def serving_input_fn(self):
        inputs = {
                "inputs_q1": tf.placeholder(shape=[None, None], dtype=tf.string),
                "q1_Len": tf.placeholder(shape=[None], dtype=tf.int32),
                "inputs_a2": tf.placeholder(shape=[None, None], dtype=tf.string),
                "42_Len": tf.placeholder(shape=[None], dtype=tf.int32)}
        return tf.estimator.export.ServingInputReceiver(inputs, inputs)

