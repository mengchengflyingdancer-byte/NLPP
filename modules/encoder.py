
from utils import registry
import tensorflow as tf
from modules.misc_utils import conv1d, dense, get_activation
import math
import numpy as np
from modules.misc_utils import weight_layers

register_module = registry.register_encoder_module


@register_module
def cnn(x, mask, hparams, activation_type=None, scope="cnn"):
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        kernel_sizes = tuple(map(int, hparams. kernel_size.split(',')))
        for i in range(hparams.enc_layers):
                x *= mask
                if i != 0:
                    x = tf.nn.dropout(x, hparams.dropout_keep_prob)
                xs = []
                for j, kernel_size in enumerate(kernel_sizes):
                    if activation_type:
                        activation = activation_type
                    else:
                        activation = get_activation (hparams.activation) if hasattr(hparams,
                                                            "activation") and i < hparams.enc_layers -1 else None
                    xi = conv1d(x, hparams, hparams. hidden_size, kernel_size, activation, use_bias=True, padding="same",
                                    name="cnn_{i}_{j}".format(i=i,j=j))
                    xs.append(xi)
            x = tf.concat(xs, axis=-1)
        return x

@register_module
def cnn_plus(x, mask, hparams, activation_type=None, scope="cnn_plus"):
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        hp_residual = hparams.get("residual") if hasattr(hparams, "residual") else False
        kernel_sizes = tuple(map(int, hparams.kernel_size.split(',')))
        emb = x
        if hparams.pos_emb:
            bsz = tf.shape(x)[0]
            if not hasattr(hparams, "pos_emb_type") or hparams.pos_emb_type == "default":
                pos_emb_dim = hparams.pos_emb_dim
                position = tf.get_variable('position', shape=[1, hparams.max_length, pos_emb_dim], dtype=tf.float32,
                                                initializer = tf.random_normal_initializer(stddev=0.05), trainable = True)
                position = tf.tile(position, (bsz, 1, 1))
                max_seq_len = tf.shape(x)[1]
                valid_position_emb = position[:, :max_seq_len, :]
                x = tf.concat([x, valid_position_emb], axiss=-1)
            else:
                tf.logging.warn(
                        "use position encoding like End-To-End Memory Networks (https: //arxiv.org/abs /1503,08895" )
                position = create_position_embedding(x.get_shape()[-1]._value, hparams.max_length + 2, mask, hparams.max_length, bsz)
                seq_len = x.get_shape().as_list()[-2]
                position = tf.slice(position, [0, 0, 0], [-1, seq_len, -1])
                x = tf.multiply(x, position)
        for i in range(hparams.enc_layers):
            x *= mask
            if i == 0 and hp_residual:
                residual = dense(x, hparams, scope='projection')
            else:
                residual = x
                x = tf.nn.dropout (x, hparams.dropout_keep_prob)
            xs =[]
            if hp_residual:
    cnn_plus()
    with.tf.variable_scope(scope, r.









