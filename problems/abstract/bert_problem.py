# coding=utf-8

import os
import tensorflow as tf
from utils import text_encoder
from utils.bert import dataset_utils as bert_dataset_utils
from utils.bert import tokenization as bert_tokenization
from problems.abstract import problem as problem_lib
from problems. dataset import maybe_download_data
from utils import generator_utils
import json


class BertTask(object):
    SINGLE_SENTENCE_CLASSIFICATION = "SINGLE_SENTENCE_CLASSIFICATION"
    PAIR_TEXT_CLASSIFICATION = "PAIR_TEXT_CLASSIFICATION"
    TEXT_SIMILARITY = "TEXT_SIMILARITY"
    RELEVANCE_RANKING = "RELEVANCE_RANKING"
    MACHINE_READING = "MACHINE_READING"


class BertProblem(problem_lib.Problem):
    # =====
    # start SUBCLASS INTERFACE
    # ===========
    def process_single_sample(self, line):
        """
            must be
            {"text_o": "", "text_b":"", "Label”:""}
            or
            {"text_a":"", "label":""}
            :param line:
            return: feature dict
        """
        raise NotImplementedError
