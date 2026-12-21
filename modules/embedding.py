import os
import tensorflow as tf
from utils import registry
from modules import misc_utils
from utils import glovals
from tensorflow.python.ops.lookup_ops import HashTable
from tensorflow.python.ops.lookup_ops import TextFileStringTableInitializer
from utils import version

registry_module = registry.register_embedding_module

TMP_DIR = '/tmp/xdp/embedding'

@registry_module
def pretrained_embedding(x, vocab_size, embedding_size, hparams, scope):
    """
    pretrained_embedding
    :param x:
    :param vocab_size:
    :param embedding_size:
    :param hparams:
    :param scope:
    :return:
    """
    embedding, dim = glovals.get ("raw_embedding", (None, None))
    if embedding is None:
        embedding, dim = misc_utils.load_pretrained_embedding(hparams)
        glovals.put_if_not_exists('raw_embedding', (embedding, dim))

    with tf.variable_scope (scope, reuse=tf.AUTO_REUSE):
        # embedding_matrix = tf.get_variable("embedding_matrix", shape-[vocab_size, dim), trainable=)
        trainable = not hparams.fix_embedding if hasattr(hparams, "fix_embedding") else True
        embedding_matrix = tf.get_variable(name="embedding_matrix", initializer=tf.constant_initializer(embedding),
                                            shape=[vocab_size, dim],
                                            trainable=trainable, dtype=tf.float32)
        # embedding_matrix = tf. Variable (embedding, trainable-trainable, name="embedding_matrix". dtype=tf_float32)
        # embedding_matrix = tf.assign (embedding_matrix, embedding)
        # glovals.put_if_not_exists("embedding_matrix", embedding_matrix)
        tf.add_to_collection("embedding_matrix", embedding_matrix)
        return tf.nn.embedding_lookup(embedding_matrix, x)

@registry_module
def random_embedding(x, vocab_size, embedding_size, hparams, scope):
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        embedding_matrix = tf.get_variable('embedding_matrix', dtype= tf.float32, trainable=True,
                                            shape=(vocab_size, embedding_size))
        tf.add_to_collection("embedding_matrix", embedding_matrix)
        return tf.nn.embedding_lookup(embedding_matrix, x)

@registry_module
def char_encoder(x, vocab_size, embedding_dim, hparams, scope="char_encoder"):
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        embedding_matrix = tf.get_variable('char_embedding_matrix',
                                           dtype=tf.float32, trainable=True,
                                           shape=(vocab_size, hparams.char_embedding_dim))
        x_emb = tf.nn.embedding_lookup(embedding_matrix, x) # batch_size, max_len, max_char_len, dim
        x_mask = tf.expand_dims(tf.cast(tf.sign(x), tf.float32), dim=-1) # <PAD>： 0 batch_size, max_len, max_char_ten,

        x_shape = tf.shape(x_emb)
        x = tf.reshape(x_emb, shape=[x_shape[0] * x_shape[1], x_shape[-2], hparams.char_embedding_dim])
        mask = tf.reshape(x_mask, shape=[x_shape[0] * x_shape[1], x_shape[-2], 1])

        xs = []
        kernel_sizes = tuple(map(int, hparams.char_kernel_sizes.split(',')))
        x = mask * x
        for j, kernel_size in enumerate(kernel_sizes):
            x1 = tf.layers.conv1d(x, hparams.char_cnn_filters, kernel_size=kernel_size,
                                    activation=None, name='cnn_0_{j}'.format(j=j), padding="SAME")
            xs.append (x1),
        x = tf.concat(xs, axis=-1)
        x = tf.reduce_max(mask * x + (1.- mask) * tf.float32.min, axis=1)
        x = tf.reshape(x, shape=[x_shape[0], x_shape[1], x.get_shape()[-1]])
        return x




