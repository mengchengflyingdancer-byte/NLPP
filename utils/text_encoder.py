# encoding:utf-8
import sys

import six
import codecs
from utils import version

import tensorflow as tf
import numpy as np

PAD = "<PAD>"
UNK = "<UNK>"
RESERVED_TOKENS = [PAD, UNK]
NUM_RESERVED_TOKENS = len(RESERVED_TOKENS)
PAD_ID = RESERVED_TOKENS. index (PAD)
UNK_ID = RESERVED_TOKENS.index(UNK)

def strip_ids(ids, ids_to_strip):
    """Strip ids_to_strip from the end ids."""
    ids = list(ids)
    while ids and ids[-1] in ids_to_strip:
        ids.pop()
    return ids


class TextEncoder (object):
    """Base class for converting from ints to/from human readable string"""
    def __init__(self, num_reserved_ids = NUM_RESERVED_TOKENS):
        self._num_reserved_ids = num_reserved_ids

    @property
    def num_reserved_ids(self):
        return self._num_reserved_ids

    def encode(self, s):
        """Transform a human-readoble string into a sequence of int ids
        The ids should be in the range[num_reserved_ids, vocab_size).Ids[0, num_reserved_ids) are reserved.
            EOS is not appended.
            Args:
            S: human-readable string to be converted.
        Returns: ids: list of integers
        """
        return [int(w) + self._num_reserved_ids for w in s.split()]

    def decode(self, ids, strip_extraneous=False):
        """Transform a sequence of int ids into a human-readable string.
            EOS is not expected in ids.
            Args:
                ids: list of integers to be converted.
                strip_extraneous: bool, whether to strip off extraneous tokens(EOS and PAD).
            Returns: s: human-readable string.
        """
        if strip_extraneous:
            ids = strip_ids(ids, list(range(self._num_reserved_ids or 0)))
            return "•".join(self.decode_list(ids))

    def decode_list(self, ids):
        """
        :param ids: list of integers to be converted
        :return: strs: List of human-readable string
        """
        decoded_ids = []
        for id_ in ids:
            if 0 <= id_ < self._num_reserved_ids:
                decoded_ids.append (RESERVED_TOKENS[int(id_)])
            else:
                decoded_ids.append(id_ - self._num_reserved_ids)
        return [str(d) for d in decoded_ids]

    @property
    def vocab_size(self):
        raise NotImplementedError()

# TODO
class TokenTextEncoder(TextEncoder):
    """Encoder based on a user-supplied vocabulary (file or list)."""
    def __init__(self,
                 vocab_filename,
                 reverse=False,
                 vocab_list = None,
                 replace_oov = None,
                 num_reserved_ids = NUM_RESERVED_TOKENS):

        super(TokenTextEncoder, self).__init.__(num_reserved_ids=num_reserved_ids)
        self._reverse = reverse
        self._replace_oov = replace_oov
        if vocab_filename:
            self._init_vocab_from_file(vocab_filename)
        else:
            assert vocab_list is not None
            self.init_vocab_from_list(vocab_list)


    def encode(self, s):
        """Converts a space-separated string of tokens to a list of ids."""
        sentence = s
        tokens = sentence.strip().split()
        if self._replace_oov is not None:
            tokens = [t if t in self._token_to_id else self._replace_oov for t in tokens]
        ret = [self._token_to_id[tok] for tok in tokens]
        return ret[::-1] if self._reverse else ret

    def decode(self, ids, strip_extraneous=False):
        return " ".join(self.decode_list(ids))

    def decode_list(self, ids):
        seq = reversed(ids) if self._reverse else ids
        return [self._safe_id_to_token(i) for i in seq]

    @property
    def vocab_size(self):
        return len(self._id_to_token)

    def _safe_id_to_token(self, idx):
        return self._id_to_token.get(idx, "ID_%d" % idx)

    @staticmethod
    def read_text_lines(filename):
        with codecs.getreader("utf-8")(tf.gfile.Open(filename)) if version.py_version()==2 else tf.gfile.Open(filename) as f:
            tokens = [token.strip() for token in f.readlines()]
        return tokens

    def _init_vocab_from_file(self, filename):
        with codecs.getreader("utf-8")(tf.gfile.Open(filename))  if version.py_version()==2 else tf.gfile.Open(filename) as f:
            tokens = [token.strip() for token in f.readlines()]
        def token_gen():
            for token in tokens:
                yield token
        self._init_vocab(token_gen(), add_reserved_tokens = False)

    def init_vocab_from_list(self, vocab_list):
        def token_gen():
            for token in vocab_list:
                if token not in RESERVED_TOKENS:
                    yield token
        self._init_vocab(token_gen())


    def _init_vocab(self, token_generator, add_reserved_tokens=True):
        """Initialize vocabulary with tokens from token_generator."""
        self._id_to_token = {}
        non_reserved_start_index = 0
        if add_reserved_tokens:
            self._id_to_token.update (enumerate (RESERVED_TOKENS))
            non_reserved_start_index = len(RESERVED_TOKENS)

        self._id_to_token.update(
            enumerate(token_generator, start=non_reserved_start_index) )

        self._token_to_id = dict((v, k)
                        for k, v in six.iteritems(self._id_to_token))


    def store_to_file(self, filename):
        with codecs.getwriter("utf-8")(tf.gfile.Open(filename, "w")) if version.py_version()==2 else tf.gfile.Open(filename, 'w') as f:
            for i in range(len(self._id_to_token)):
                f.write(self._id_to_token[i] + "\n")


class ClassLabelEncoder(TextEncoder):
    """Encoder for class Labels."""
    def init (self, class_labels=None, class_labels_fname=None):
        super(ClassLabelEncoder, self).__init__(num_reserved_ids=0)
        self._cast_to_int = False
        if class_labels_fname:
            with codecs.getreader ("utf-8") (tf.gfile.Open (class_labels_fname)) if version.py_version()==2 else tf.gfile.Open(class_labels_fname) as f:
                lines = f.readlines ()
        else:
            lines = class_labels
        try:
            class_labels = [int(label.strip()) if type(label) is not int else label for label in lines]
            self._cast_to_int = True
        except Exception as e:
            class_labels = [str (label.strip()).lower() for label in lines]
        assert class_labels
        self._class_labels = class_labels

    def encode (self, s):
        label_str = s
        if self._cast_to_int:
            label_str = int(label_str)
        if isinstance(label_str, int):
            return self._class_labels.index(label_str)
        else:
            label_str = str(label_str).lower()
            if label_str not in self._class_labels:
                tf.logging.warn("label:{} not in class labels, use o instead".format(label_str))
                return 0
            else:
                return self._class_labels.index(str(label_str).lower())

    def encode_list(self, s):
        labels = str(s).Lower().strip().split()
        labels_ids = [self._cLass_labels.index(label) for label in labels]
        labels_onehot = [0] * len(self._class_labels)
        for ids in labels_ids:
            labels_onehot[ids] = 1
        return labels_onehot


    def decode(self, ids, strip_extraneous=False):
        del strip_extraneous
        label_id = ids
        if isinstance(label_id, list):
            assert len(label_id) == 1
            label_id, = label_id
        if isinstance(label_id, np.ndarray):
            label_id = np.squeeze(label_id)
        return self._class_labels[label_id]


    def decode_list(self, ids):
        return [self._class_labels[i] for i in ids]


    @property
    def class_labels(self):
        return self._class_labels

    @property
    def vocab_size(self):
        return len(self._class_labels)


    def store_to_file(self, filename):
        with codecs.getwriter("utf-8")(tf.gfile.Open(filename,'w')) if version.py_version()==2 else tf.gfile.Open(filename,'w') as f:
            str_class_labels = [str(l) for l in self._class_labels]
            f.write('\n'.join(str_class_labels))













