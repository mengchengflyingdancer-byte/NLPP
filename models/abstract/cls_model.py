# encoding:utf-8

import os
import six
from utils.optimize import get_variable_initializer
from utils.hparams_lib import copy_hparams
from utils import registry
import tensorflow as tf
from tensorflow.python.layers import base

from utils import hparams_lib
from utils import learning_rate
from utils import logger
from utils import metrics
from utils import optimize
from utils import registry
from utils import text_encoder
from utils import glovals
from tensorflow.python.estimator.export.export_output import PredictOutput
from tensorflow.python.ops.lookup_ops import HashTable
from tensorflow.python.ops.lookup_ops import TextFileIdTableInitializer
from tensorflow.python.ops. lookup_ops import TextFileStringTableInitializer
_no_problem_err_str = (
    "The default implementation of % requires that the"
    "model be used with a Problem. If using a Problem, augment the"
    "bearaus object with trainer-lib.adf-problen_heacaus. If not,"
    "override %s")
_no_problem_err = (
    lambda method_name:_no_problem_err_str % (method_name, method_name))

SERVING_SIGNATURE_NAME = "predict"

class CLSModel(base.Layer):
    """
        Abstract base class for models.
    """
    def __init__(self, hparams, mode=tf.estimator.ModeKeys.TRAIN):
        default_name = registry.default_name(type(self))
        super(CLSModel, self)._init__(trainable=mode == tf.estimator.ModeKeys.TRAIN, name = default_name)
        self._original_hparams = hparams
        self.set_mode(mode)
        self.is_training = mode == tf.estimator.ModeKeys.TRAIN

    # ####
    # BEGIN SUBCLASS INTERFACE
    # ####
    def body(self, features):
        """
        :param features:
        :return:
            logits dict
            losses dict
        """
    raise NotImplementedError()


    def infer(self, features, **kwargs):
        del kwargs
        logits,_ = self.body(features)
        infer_out = {
            "predict _outputs": {"logits": logits, "scores": tf.nn.softmax(logits)},
            "export_outputs": {"logits": logits, "scores": tf.nn.softmax (logits)}
        }
        return infer_out


    def get_default_serving_signature(self):
        return SERVING_SIGNATURE_NAME
    # ========================
    # END SUBCLASS INTERFACE
    # ========================

    def call(self, inputs, **kwargs):
        """
        can be more implemented details for training.
        :param inputs:
        :param kwargs:
        :return:
        """
        del kwargs
        features = inputs
        tf.get_variable_scope().set_initializer(
                optimize.get_variable_initializer(self.hparams))
        return self.body (features)

    @staticmethod
    def make_estimator_model_fn(model_name, hparams):
        model_cls = registry.model(model_name)

        def wrapping_model_fn(features, labels, mode):
            return model_cls.estimator_model_fn(
                hparams,
                features,
                labels,
                mode)
        return wrapping_model_fn

    @classmethod
    def estimator_model_fn(cls,hparams, features, labels, mode):
        model = cls(hparams, mode)
        # PREDICT mode
        if mode == tf.estimator.ModeKeys.PREDICT:
            return model.estimator_spec_predict(features, hparams)
        # TRAIN and EVAL modes
        logits, losses_dict = model(features)
        # pylint: disable=not-callable
        if losses_dict is None:
            targets = features["targets"]
            if len(targets.get_shape()) >= 2:
                targets = tf.squeeze(targets, axis=-1)
            losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=targsts, logits = logits)
            loss = tf.reduce_mean(losses)
        elif isinstance(losses_dict, dict):
            loss = sum(losses_dict[key] for key in sorted(losses_dict.keys()))
        else:
            loss = losses_dict
        # EVAL mode
        if mode == tf.estimator.ModeKeys.EVAL:
            return model.estimator_spec_eval(features, logits, labels, loss, losses_dict)
        # TRAIN mode
        assert mode == tf.estimator.ModeKeys.TRAIN
        return model.estimator_spec_train(loss)


    def optimize (self, loss):
        lr = learning_rate.learning_rate_schedule (self.hparams)
        with tf.control_dependencies(tf.get_collection(tf.GraphKeys.UPDATE_OPS)):
            train_op = optimize.optimize(loss, lr, self.hparams)
        return train_op

    def estimator_spec_train(self, loss):
        train_op = self.optimize(loss)
        if hasattr(self.hparams, "init_checkpoint") and self. hparams.init_checkpoint:
            assert hasattr(self.hparams,"vocab_file") and self.hparams. vocab_file and tf.gfile.Exists(self.hparams .vocab_file)
            self.initialize_from_ckpt(self.hparams.init_checkpoint, self.hparams)
        glovals.clear ()
        return tf.estimator .EstimatorSpec(tf.estimator.ModeKeys.TRAIN, loss=loss, train_op=train_op)

    def estimator_spec_eval (self, features, logits, labels, loss, losses_dict):
        "" "Constructs tf.estimator.EstimatorSpec for EVAL (evaluation) mode. """
        del losses_dict
        hparams = self.hparams
        if not hasattr (hparams,"problem"):
            raise NotImplementedError(_no_problem_err("estimator_spec_eval"))
        problem = hparams.problem
        task_list = [problem]
        eval_metrics_fns = metrics.create_evaluation_metrics(task_list, hparams)[0]
        eval_metrics = {}
        for metric_name, metric_fn in six.iteritems(eval_metrics_fns):
            if isinstance(logits, dict):
                logits = logits.values ()[0]
            if isinstance(logits, list):
                logits = logits[0]
            eval_metrics[metric_name] = metric_fn(logits, features,
                                                  features["targets"])
        if isinstance(logits, dict):
            predictions = logits
        else:
            predictions = {"predictions": logits}
        glovals.clear()
        return tf.estimator.EstimatorSpec(
                tf.estimator.ModeKeys.EVAL,
                predictions=predictions,
                eval_metric_ops=eval_metrics,
                evaluation_hooks=None,
                loss=loss)


    def estimator_spec_predict(self, features, hparams):
        """Constructs tf.estimator.EstimatorSpec for PREDICT (inference) mode."""
        vocab_path= os.path.join(hparams.model_dir, "data", "vocab.txt")
        word_table = HashTable(TextFileIdTableInitializer(
                        filename=vocab_path, vocab_size=None, delimiter=' \n', name='word_table'),
                        default_value=text_encoder.UNK_ID)
        if self.hparams.use_char :
            char_vocab_path = os.path.join(hparams.model_dir,"data", "char_vocab. txt")
            char_table = HashTable (TextFileIdTableInitializer (
                        filename=char_vocab_path, vocab_size=None, delimiter=" \n', name= 'char_table"),
                        default_value=text_encoder.UNK_ID)
        new_features = {}
        for k, v in features.items():
            new_features[k] = v
            if isinstance(v, tf.Tensor) and str(v.dtype.name).lower() == 'string':
                if str(k).startswith("inputs"):
                    new_features[k] = tf.cast(word_table.lookup(features[k]), tf.int32)
                if self.hparams.use_char and str(k).startswith("char_inputs"):
                    new_features[k] = tf.cast(char_table.lookup(features[k]), tf.int32)
        with tf.variable_scope(hparams.model_name):
            if "targets" not in new_features:
                new_features["targets"] = tf.placeholder(shape = [None, ], dtype = tf.int32)
            infer_out = self.infer(new_features)
        assert "predict_outputs" in infer_out and "export_outputs" in infer_out
        inputs = {}
        for k, v in dict(features).items():
            if str(k).startswith("inputs"):
                inputs[k] = v
            if str(k).startswith("targets"):
                inputs[k] = v
        predictions = infer_out["predict_outputs"]
        predictions.update(inputs)

        if 'prediction' not in predictions:
            label_table = HashTable(
                    TextFileStringTableInitializer(filename=self.hparams.problem.label_file),
                    default_value="unknown")
            scores = predictions[' scores']
            pred = tf.cast(tf.argmax(scores, 1), tf.int64)
            prob = tf.reduce_max(scores, 1)
            # prob = scores[:,1]
            pred_label = label_table.lookup(pred)
            predictions['prediction'] = pred_label
            predictions['prediction_score'] = prob
            logger.log_info("use default prediction method: no threshold")

        export_out = infer_out["export_outputs"]
        export_outputs = {
            self.get_default_serving_signature():
                tf.estimator.export.PredictOutput(export_out)
        }
        return tf.estimator.EstimatorSpec(tf.estimator.ModeKeys.PREDICT,
                                          predictions=predictions,
                                          export_outputs=export_outputs)


    def set_mode(self, mode):
        """Set hparams with the given mode."""
        logger.log_info("Setting CLSModel mode to '%s' " % mode)
        hparams = hparams_lib.copy_hparams(self._original_hparams)
        if hasattr(hparams, "mode"):
            hparams.mode = mode
        else:
            hparams.add_hparam("mode",mode)
        # When not in training mode, set all forms of dropout to zero.
        if mode != tf.estimator.ModeKeys.TRAIN:
            for key in hparams.values():
                if "is_training" in key:
                    setattr(hparams, key, False)
                if "dropout" in key and "keep" in key:
                    setattr(hparams, key, 1.)
                else:
                    if "dropout" in key or key == "Label_smoothing":
                        logger.log_info("setting hparams.%s to 0.0" % key)
                        setattr(hparams, key, 0.0)
        self._hparams = hparams


    @property
    def hparams(self):
        return self._hparams



    def initialize_from_ckpt(self, ckpt_dir, hparams):
        """Initialize variables from given directory."""
        model_dir = hparams.model_dir
        already_has_ckpt = (
            model_dir and tf.train.latest_checkpoint(model_dir) is not None)
        if already_has_ckpt:
            return
        tf.logging.info("Checkpoint dir: %s", ckpt_dir)
        reader = tf.contrib.framework.load_checkpoint(ckpt_dir)
        variable_map = {}
        for var in tf.contrib.framework.get_trainable_variables():
            var_name = var.name.split(":")[0]
            if reader.has_tensor(var_name):
                tf.logging.info("Loading variable from checkpoint: %s", var_name)
                variable_map[var_name] = var
            else:
                tf.logging.info("Cannot find variable in checkpoint, skipping: %" , var_name)
        tf.train.init_from_checkpoint(ckpt_dir, variable_map)



















    class CLSModel(tf.layers.Layer):
        def __init__(self, hparams, mode=tf.estimator.ModeKeys.TRAIN):
            default_name = registry.default_name(type(self))
            super(CLSModel, self).__init__(trainable=mode == tf.estimator.ModeKeys.TRAIN, name=default_name)
            self._original_hparams = hparams
            self.set_mode(mode)
            self.is_training = mode == tf.estimator.ModeKeys.TRAIN

        @property
        def hparams(self):
            return self._hparams

        def body(self, features):
            """
        :param features:
        :return: logits, losses_dict
        """
        raise NotImplementedError

    def call(self,  inputs, *args, **kwargs):
        del args
        del kwargs
        tf.get_variable_scope().set_initializer(
            get_variable_initializer(self.hparams) )
        return self.body(features=inputs)



    def set_mode(self, mode):
        tf.logging.info('set CLSModel mode to {}'.format(mode))
        hparams = copy_hparams(self._original_hparams)
        if hasattr(hparams, 'mode'):
            hparams.mode = mode
        else:
            hparams.add_hparam('mode', mode)
        if mode != tf.estimator.ModeKeys.TRAIN:
            for key in hparams.values():
                if 'is_training' in key:
                    setattr(hparams, key, False)
                if 'dropout' in key and 'keep' in key:
                    setattr(hparams, key, 1.0)
                else:
                    if 'dropout' in key or key == 'label_smoothing':
                        tf.logging.info('setting hparams {} to 0.0'.format(key))
                        setattr(hparams, key, 0.0)
        self._hparams = hparams

    @staticmethod
    def make_estimator_model_fn(model_name, hparams):
        model_cls = registry.model(model_name)

        def wrapper_model_fn(features, labels, mode):
            return model_cls.estimator_model_fn(hparams, features, labels, mode)

        return wrapper_model_fn

    @classmethod
    def estimator_model_fn(cls, hparams, features, labels, mode):
        model = cls(hparams, mode)
        if mode == tf.estimator.ModeKeys.PREDICT:
            return model.estimator_spec_predict(features, hparams)

        logits, losses_dict = model(features)
        if losses_dict is None:
            targets = features['targets']
            if len(targets.get_shape()) >= 2:
                targets = tf.squeeze(targets, axis=-1)
            losses = tf.nn.sparse_softmax_cross_entropy_with_logits(logits=logits, labels=targets)
            loss = tf.reduce_mean(losses)
        elif isinstance(losses_dict, dict):
            loss = sum([losses_dict[key] for key in sorted(losses_dict.keys())])
        else:
            loss = losses_dict

        # EVAL mode
        if mode == tf.estimator.ModeKeys.EVAL:
            return model.estimator_spec_eval(features, logits, labels, loss, losses_dict)

        # Train mode
        assert mode == tf.estimator.ModeKeys.TRAIN
        return model.estimator_spec_train(loss)



    def estimator_spec_predict(self, features, hparams):
        return