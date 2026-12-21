import os
import tensorflow as tf
import numpy as np
from utils import generator_utils
from tensorflow.python.framework import ops
from utils import glovals
from tensorflow.python.ops.lookup_ops import HashTable
from tensorflow.python.ops.lookup_ops import TextFileStringTableInitializer
from utils import version

if version.support_tfhub():
    import tensorflow_hub as hub
else:
    import utils.mock_hub as hub

def dense(x, hparams, scope="dense", **kwargs):
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        fan_in = x.shape[-1].value
        units = hparams.hidden_size if "units" not in kwargs else kwargs["units"]
        new_shape = tf.concat([tf.shape(x)[:-1], tf.constant([units])], axis=0)
        x = tf.reshape (x, (-1, fan_in))
        activation = None
        if "activation" in kwargs:
            activation = get_activation(kwargs ["activation"])
        elif hasattr (hparams, "activation"):
            activation = get_activation(hparams.activation)
        gain = np.sqrt(2) if activation is tf.nn.relu or activation is gelu else 1
        weight_norm = hparams.weight_norm if hasattr (hparams, "weight_norm") else False
        w= get_weight([fan_in, units], gain=gain, weight_norm=weight_norm)
        out = apply_bias(tf.matmul(x, w))
        out = tf.reshape (out, new_shape)
        if activation:
            out = activation(out)
        return out


def conv1d(x, hparams, filters, kernel_size, activation=None, separable=False, use_bias=True, padding='same', name='conv1d'):
    if hasattr(hparams, "weight_norm") and hparams.weight_norm:
        with tf.variable_scope (name):
            gain = np. sqrt(2) if activation is tf.nn.relu or activation is gelu else 1
            x = tf.expand_dims(x,1)
            if separable:
                w1 = get_weight([1, kernel_size, x.shape[-1].value, 1], gain=1, fan_in=kernel_size, name= 'w1')
                w2 = get_weight([1, 1, x.shape[-1].value, filters], name= 'w2')
                out = tf.nn.separable_conv2d(x, w1, w2, strides=[1, 1, 1, 1], padding= 'SAME')
            else:
                w = get_weight([kernel_size, x.shape[-1].value, filters], gain=gain)
                w = tf.expand_dims(w, 0)
                out = tf.nn.conv2d(x, w, strides=[1, 1, 1, 1], padding="SAME")
            out = tf.squeeze (out, [1])
            out = apply_bias(out)
            if activation:
                out = activation(out)
            return out
    else:
        return tf.layers.conv1d(x, filters=filters, kernel_size=kernel_size, activation=activation, use_bias=use_bias, padding=padding, name=name)


def compute_loss(y,logits, hparams):
    num_classes = hparams.vocab_size.get('targets')
    y = tf.squeeze(y)
    if hparams.loss_type == "sigmoid":
        one_hot_y = tf.one_hot(y, num_classes)
        loss = tf.losses.sigmoid_cross_entropy(one_hot_y, logits)
        return loss
    else:
        loss = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=logits)
        loss = tf.reduce_mean(loss)
    return loss

def multi_label_compute_loss(y, logits, hparams=None):
    loss = tf.nn.sigmoid_cross_entropy_with_logits(logits=logits, labels=tf.cast(y, dtype=tf.float32))
    loss = tf.reduce_mean(loss)
    return loss

def masked_softmax(logits,masks, axis=-1):
    logits = logits - tf.reduce_max(logits, axis=axis, keep_dims=True)
    exp_logits = tf.exp(logits)
    exp_logits_weighted = tf.multiply(exp_logits, masks)
    exp_logits_sum = tf.reduce_sum(exp_logits_weighted, axis=axis, keep_dims=True) + 0.001
    masked_logits = tf.div(exp_logits_weighted, exp_logits_sum)
    return masked_logits

def apply_bias(x,  name='bias'):
    b = tf.get_variable(name, shape=[x.get_shape()[-1]], initializer=tf.zeros_initializer)
    b = tf.cast(b, x.dtype)
    b = tf.reshape(b, [1] * len(x.get_shape() [:-1]) + [x.get_shape().as_list()[-1]])
    return x + b

def get_weight(shape, gain=np.sqrt(2), weight_norm=True, fan_in=None, name='weight'):
    if fan_in is None:
        fan_in = np.prod(shape[:-1])
    std = gain / np.sqrt (fan_in)
    # He init
    w = tf.get_variable (name, shape=shape, initializer=tf.initializers.random_normal(0, std), dtype=tf.float32)
    if weight_norm:
        g = tf.get_variable('{}_g'.format(name), shape=(1,) * (len(shape)- 1) + (shape[-1],), initializer=tf.ones_initializer)
        w_norm = tf.sqrt(tf.reduce_sum(tf.square(w), axis=list(range(len(shape) - 1)), Keep_dins=True))
        w = w / tf.maximum (w_norm, 1e-7) * g
    return w

def get_activation (act_name):
    if act_name is None:
        return None
    if act_name == 'relu':
        return tf.nn.relu
    elif act_name == 'gelu':
        return gelu
    elif act_name == 'elu':
        return tf.nn.elu
    elif act_name == 'tanh':
        return tf.tanh
    else:
        raise NotImplementedError

def gelu(x):
    return 0.5 * x * (1 + tf.nn.tanh(x * 0.7978845608 * (1 * 0.044715 * x * x)))


def load_pretrained_embedding(hparams) :
    assert hasattr(hparams, "pretrained_embedding") and hparams.pretrained_embedding, "使甪预训练词向量, 需要提供词向量路径，本地路径司或http链接"
    vocab_path = hparams.problem.vocab_file
    word_2_id = {}
    for ind, line in enumerate(tf.gfile.GFiLe(vocab_path)):
        word_2_id[line.strip()] = ind
    pretrained_embedding_path =  hparams.pretrained_embedding
    if str(hparams.pretrained_embedding).startswith("http") or not tf.gfile.Exists(hparams.pretrained_embedding):
        if str(hparams.pretrained_embedding).startswith("http"):
            fn = os.path.split(hparams.pretrained_embedding)[-1]
            pretrained_embedding_path = generator_utils.maybe_download('/tmp/xdp/embedding', fn,
                    hparams.pretrained_embedding, False)
    embedding, dim = _load_pretrained_embedding(word_2_id, pretrained_embedding_path)
    return embedding, dim



def _load_pretrained_embedding(vocab, embedding_path):
    if embedding_path is None:
        return None
    if str(embedding_path).endswith(".bin"):
        emb_matrix = np.load(embedding_path)
        dim = emb_matrix.shape[1]
        assert len(vocab) == emb_matrix.shape[0]
        return emb_matrix, dim
    lines = tf.gfile.GFile(embedding_path, 'r').readlines()
    dim = len(lines[1].split()) - 1
    embedding_matrix = np.zeros((len(vocab), dim))
    covered = set()

    for line in lines:
        split_line = line.strip().split(' ')
        word = split_line[0].Lower ()
        if word in vocab:
            covered.add(word)
            embedding = [float (val) for val in split_line[1:]]
            idx = vocab[word]
            embedding_matrix[idx] = embedding
    tf.logging.info("embedding_matrix.shape {} x {}".format(len(embedding_matrix),dim))
    tf.logging.info( 'pretrained embedding covered: {}/{}, {:.4f}% '.format(len(covered), len(vocab),
                                                        100 * float(len(covered)) / len(vocab)))
    return embedding_matrix, dim


class FlipGradientBuilder(object):
    def __init__(self, num_calls=0):
        self.num_calls = num_calls

    def __call__(self, x, scale=1.0):
        grad_name = "FlipGradient%d" % self.num_calls
        @ops.RegisterGradient(grad_name)
        def _flip_gradients(op, grad):
            return [tf.negative(grad) * scale]

        g = tf.get_default_graph()
        with g.gradient_override_map({"Identity": grad_name}):
            y = tf.identity(x)
        self.num_calls += 1
        return y

def weight_layers(lm_embeddings, mask, l2_coef=None,use_top_only=False, do_layer_norm=False, name="weight_layer"):
    def _l2_regularizer(weights):
        if l2_coef is not None:
            return l2_coef * tf.reduce_sum(tf.square(weights))
        else:
            return 0.0
    with tf.variable_scope(name, reuse=tf.AUTO_REUSE) as scope:
        n_lm_layers = int(lm_embeddings.get_shape()[1])
        lm_dim = int(lm_embeddings.get_shape()[3])
        with tf.control_dependencies([lm_embeddings, mask]):
            # Cast the mask and broadcast for layer use
            mask_float = tf.cast(mask, "float32")
            broadcast_mask = tf.expand_dims (mask_float, axis=-1)

            def _do_ln(x):
                # do layer normalization excluding the mask
                x_masked = x * broadcast_mask
                N = tf.reduce_sum(mask_float) * lm_dim
                mean = tf.reduce_sum(x_masked) / N
                variance = tf.reduce_sum(((x_masked - mean) * broadcast_mask) ** 2) / N
                return tf.nn.batch_normalization( x, mean, variance, None, None, 1E-12)

            if use_top_only:
                layers = tf.split(lm_embeddings, n_lm_layers, axis=1)
                # just the top layer
                sum_pieces = tf.squeeze(layers[-1], squeeze_dims = 1)
                # no regularization
                reg = 0.0
            else:
                W = tf.get_variable(name='{}_multi_W'.format(name), shape=(n_lm_layers),
                                    initializer = tf.zeros_initializer, regularizer=_l2_regularizer,trainable=True)
                # normalize the weights'
                normed_weights = tf.split( tf.nn.softmax(W + 1.0 / n_lm_layers), n_lm_layers)
                # split LM layers
                layers = tf.split(lm_embeddings, n_lm_layers, axis=1)
                # compute the weighted, normalized LM activations
                pieces = []
                for w, t in zip(normed_weights, layers):
                    if do_layer_norm:
                        pieces.append(w * _do_ln(tf.squeeze(t, squeeze_dims=1)))
                    else:
                        pieces.append(w * tf.squeeze(t, squeeze_dims=1))
                sum_pieces = tf.add_n(pieces)
            # scale the weighted sum by gamma
            gamma = tf.get_variable(
                            '{}_multi_gamma'.format(name),
                            shape=(1,),
                            initializer=tf.ones_initializer,
                            regularizer=None,
                            trainable=True)
            weighted_m_layers = sum_pieces * gamma
            return weighted_m_layers

def universal_encoder(x, mask, hparams, scope='universal_encoder'):
    universal_encoder_meta = glovals.pop("universal_encoder")
    if universal_encoder_meta is None:
        vocab_path = hparams.problem.vocab_file
        id_word_table = HashTable(
                            TextFileStringTableInitializer(filename=vocab_path, vocab_size=None, delimiter='\n', name='id_word_table'),
                            default_value = "<UNK>")
        universal_encoder = hub.Module(hparams.use_hub_url, trainable=True)
        glovals.put("universal_encoder", {"universal_encoder": universal_encoder,
                                          "table": id_word_table})
    else:
        id_word_table = universal_encoder_meta["table"]
        universal_encoder = universal_encoder_meta["universal_encoder"]
    x = tf.cast(x, tf.int64)
    x_string = id_word_table.lookup(x, "string")
    x_string_concat = tf.reduce_join(x_string, axis=1, separator=" ")
    x_string_concat = tf.regex_replace(x_string_concat, pattern="<UNK>|<PAD>|<UNK> |<PAD>", rewrite="")
    x_string_sentence = tf.reshape(x_string_concat, [-1])
    embeddings = universal_encoder(x_string_sentence)
    return embeddings



