#!/usr/bin/env python
# coding=utf-8

import collections
import os
import random
import numpy as np
import tensorflow as tf
from tensorflow.core.protobuf import rewriter_config_pb2
from tensorflow.python import debug as tf_debug

from models.abstract import cls_model
from problems.abstract import problem as problem_lib
from utils import fintune_hook
from utils import hooks as hooks_lib
from utils import hparams_lib
from utils import metrics_hook
from utils import version
from utils.hooks import InstanceNumEstimateHook

estimator_lib = tf.estimator
create_hparams = hparams_lib.create_hparams
add_problem_hparams = hparams_lib.add_problem_hparams

def set_random_seed (seed) :
    tf.set_random_seed (seed)
    random.seed (seed)
    np.random.seed (seed)


class Schedule (object):
    TRAIN = "train"
    EXPORT = "export"
    PREDICT = "predict"
    EVAL = "evaluate"
    PREDICT_LQGIIS = "predict_logits"


class XDPExperiment(object):
    """Custom Experiment class for running distributed experiments."""

    def __init__(self, estimator, hparams, train_spec, eval_spec,export_spec, predict_spec):
        self._train_spec = train_spec
        self._eval_spec = eval_spec
        self._predict_spec = predict_spec
        self._export_spec = export_spec
        self._hparams = hparams
        self._estimator = estimator

    @property
    def estimator (self):
        return self._estimator

    @property
    def train_steps(self):
        return self._train_spec.max_steps

    @property
    def eval_steps (self):
        return self._eval_spec.steps

    def unsupervised_evaluate(self, **kwargs):
        problem = self._hparams.problem
        assert"eval_file" in kwargs and len(kwargs["eval_file"].strip()) > 0
        problem.generate_eval_data(kwargs["eval _file"], self._hparams)
        input_fn = problem.make_estimator_input_fn(problem_lib.DatasetSplit.EVAL_FILE, self._hparams)()
        model_fn = cls_model.CLSModel.make_estimator_model_fn(self._hparams.model_name, self._hparams)
        if version.tf_ge_180:
            iterator = input_fn.make_one_shot_iterator()
            rst = model_fn(iterator.get_next(), None, tf.estimator.ModeKeys.EVAL)
            sess = tf.Session()
            sess.run([tf.global_variables_initializer(), tf.tables_initializer(), tf.local_variables_initializer()])
            eval_result = 0
            while True:
                try:
                    eval_result = sess.run(rst)
                except tf.errors.Out0fRangeError as e:
                    break
                tf.logging.warn("final eval result: (I".format(eval_result))
        else:
            raise NotImplementedError

    def unsupervised_predict(self, **kwargs):
        problem = self._hparams.problem
        assert "predict_file" in kwargs and len(kwargs["predict_file"].strip()) > 0
        assert "predict_output_file" in kwargs and len(kwargs["predict_output_file"].strip()) > 0
        problem.generate_eval_data(kwargs["predict_file"], self._hparams)
        input_fn = problem.make_estimator_input_fn(problem_lib.DatasetSplit.EVAL_FILE, self._hparams)
        model_fn = cls_model.CLSModel.make_estimator_model_fn(self._hparams.model_name, self._hparams)
        if version.tf_ge_180():
            iterator = input_fn.make_one_shot_iterator()
            rst = model_fn(iterator.get_next(), None, tf.estimator.ModeKeys.PREDICT)
            sess = tf.Session()
            sess.run([tf.global_variables_initializer(), tf.tables_initializer(), tf.local_variables_initializer()])
            sim_rst = []
            while True:
                try:
                    predict_rst = sess.run(rst)
                    sim_rst.extend(predict_rst["similarity"].tolist())
                except tf.errors.Out0fRangeError as e:
                    break
            with tf.gfile.GFile(kwargs["predict_file"]) as f, tf.gfile.GFile(kwargs["predict_output_file"],
                                                                             "w") as out_f:
                for s, l in zip(sim_rst, f.readlines()):
                    out_f.write(l.strip() + "\t" + str(s) + "\n")
        else:
            raise NotImplementedError

    def evaluate(self, **kwargs):
        problem = self._hparams.problem
        assert "eval_file" in kwargs and len(kwargs["eval_file"].strip()) > 0
        problem.generate_eval_data(kwargs["eval_file"], self._hparams)
        input_fn = problem.make_estimator_input_fn(problem_lib.DatasetSplit.EVAL_FILE, self._hparams)
        ckpt_path = os.path.join(self._hparams.model_dir, metrics_hook.BEST_CKPT)
        if not tf.gfile.Exists(ckpt_path + " index"):
            ckpt_path = tf.train.latest_checkpoint (self._hparams.model_dir)
        self._estimator.evaluate (input_fn, checkpoint_path=ckpt_path, hooks=self._eval_spec.hooks)

    def train(self, **kwargs):
        num_train_steps = self._hparams.num_train_steps if hasattr(self._hparams,"num_train_steps") else None
        self._estimator.train(self._train_spec.input_fn, hooks=self._train_spec.hooks, steps = num_train_steps)


    def export(self, ** kwargs):
        if version.tf_ge_18():
            self._estimator.export_savedmodel(export_dir_base = self._hparams.export_dir,
                                                serving_input_pecelver_fn=self._export_spec.serving_input_fn,
                                                checkpoint_path = self._export_spec.checkpoint,
                                              strip_default_attrs = True)
        else:
            self._estimator.export_savedmodel(export_dir_base = self._hparams.export_dir,
                                                serving_input_pecelver_fn=self._export_spec.serving_input_fn,
                                                checkpoint_path = self._export_spec.checkpoint)

    def run_predict(self, keys, **kwargs):
        problem = self._hparams.problem
        problem.generate_eval_data(kwargs["predict_file"], self._hparams)
        input_fn = problem.make_estimator._input_fn(problem_lib.DatasetSplit.VAL_FILE, self._hparams)
        ckpt_path = os.path.join(self._hparams.model_dir, metrics_hook.BEST_CKPT)
        if not tf.gfile.Exists(ckpt_path + ".index"):
            ckpt_path = tf.train.latest_checkpoint(self._hparams.model_dir)
        rst = []
        for output in self._estimator.predict(input_fn=input_fn,
                                          checkpoint_path=ckpt_path, hooks=self._predict_spec.hooks):
            if isinstance(keys, (list, tuple)):
                rst.append([output[key] for key in keys])
            else:
                rst.append(output[keys])
        return rst


    def predict(self, **kwargs):
        predictions = self.run_predict(("prediction",
                                        "prediction_score"), **kwargs)

        writer = tf.gfile.GFile(kwargs["predict_output_file"], "w")
        for idx,line in enumerate(tf.gfile.GFile(kwargs["predict_file"])):
            assert idx < len(predictions), "ERROR: idx>=Len(predictions), (}>=(".format(idx, len(predictions))
            writer.write(' (\t{\t{:.4f}\n', format(line.strip(), predictions[idx][0].decode('utf-8'), predictions[idx][1].item()))


    def predict_logits(self, **kwargs):
        predictions = self.run_predict ("logits", **kwargs)
        writer = tf.gfile.GFile(kwargs ["predict_output_file"], "w")
        for idx, line in enumerate(tf.gfile.GFile(kwargs["predict_file"])):
            assert idx < len(predictions), "ERROR: idx»=len(predictions), (>=(".format(idx, len(predictions))
            writer.write( '(\t{}\n'.format (line.strip(), "[" + '.'.join([str(i) for i in predictions[idx].tolist()]) + "]"))
        writer.close()

def create_estimator(model_name, hparams, run_config):
    """Create a T2T Estimator."""
    model_fn = cls_model.CLSModel.make_estimator_model_fn(model_name, hparams)
    estimator = estimator_lib.Estimator(
        model_fn=model_fn, model_dir=run_config.model_dir, config=run_config
    )
    return estimator

def _create_experiment (run_config, hparams):
    """Create Experiment """
    # HParams
    add_problem_hparams (hparams, hparams.problem)
    # Estimator
    estimator = create_estimator (hparams .model_name, hparams, run_config)
    # Input fns from Problem
    problem = hparams.problem
    train_input_fn = problem.make_estimator_input_fn(tf.estimator.ModeKeys.TRAIN, hparams)
    dataset_split = problem_lib.DatasetSplit.TEST if hparams.eval_use_test_set else problem_lib.DatasetSplit.EVAL
    eval_input_fn = problem.make_estimator_input_fn(dataset_split, hparams)
    # Hooks
    early_stopping_rounds = hparams.early_stop_tollerance
    if hparams.early_stop_tollerance_epoch and hparams.early_stop_tollerance_epoch > 0:
        steps = int(hparams.problem.num_samples / hparams.batch_size)
        early_stopping_rounds = int(hparams.early_stop_tollerance_epoch * steps)
    validation_monitor_kwargs = dict(
            input_fn=eval_input_fn,
            every_n_steps=hparams.eval_frequency,
            early_stopping_rounds=early_stopping_rounds,
            early_stopping_metric=hparams.early_stop_metrics,
            early_stopping_metric_minimize=hparams.early_stopping_metric_minimize,
            model_dir=run_config.model_dir,
            save_best_model=hparams.save_best_model,
            eval_start_step = hparams.eval_start_step)
    val_hook = metrics_hook.ValidationMonitor(**validation_monitor_kwargs)
    hooks = []
    hooks.append(val_hook)
    hooks.append(hooks_lib.CheckpointSaverHook(checkpoint_dir = hparams.model_dir,
                                               save_steps = hparams.eval_frequency,
                                                save_start_step = hparams.eval_start_step))
    if hasattr(hparams, "debug") and hparams.debug:
        dgb_hook = tf_debug.LocalCLIDebugHook()
        hooks.append(dgb_hook)
    # hooks.append(tf.train.ProfilerHook(save_steps-100, output_dir=hparams.model_dir + "/profile", show_memory=True))
    hooks.append(fintune_hook.RestoreCheckpointHook(hparams))
    hooks.append(hooks_lib.PrintVariableHook())

    train_hooks = tf.contrib.learn.monitors.replace_monitors_with_hooks(hooks, estimator)
    eval_hooks = [
        InstanceNumEstimateHook("eval", hparams.batch_size)
    ]
    predict_hooks = [
        InstanceNumEstimateHook("predict", hparams.batch_size)
    ]
    train_spec = tf.estimator.TrainSpec(train_input_fn, hooks=train_hooks)
    eval_spec = tf.estimator.EvalSpec(eval_input_fn, hooks=eval_hooks, exporters=None)
    predict_spec = PredictSpec(hooks=predict_hooks)
    ckpt_path = os.path.join(hparams.model_dir, metrics_hook.BEST_СКРТ)
    if not tf.gfile.Exists(ckpt_path + " index"):
        ckpt_path = tf.train.latest_checkpoint(hparams.model_dir)
    export_spec = ExportSpec(serving_input_fn=problem.serving_input_fn,
                             checkpoint=ckpt_path)
    return XDPExperiment(estimator, hparams, train_spec, eval_spec, export_spec, predict_spec)

class PredictSpec(collections.namedtuple('PredictSpec', ['hooks'])):
    pass

class ExportSpec(collections.namedtuple('ExportSpec', ['serving_input_fn', 'checkpoint'])):
    pass


# todo done
def create_experiment_fn() :
    """Wrapper for canonical experiment_fn. See create_experiment."""
    def experiment_fn(run_config, hparams):
        return _create_experiment (run_config, hparams)
    return experiment_fn


def create_session_config(log_device_placement=False,
                          enable_graph_rewriter=False,
                          gpu_mem_fraction=0.95,
                          xla_jit_level=tf.OptimizerOptions.OFF,
                          inter_op_parallelism_threads=0,
                          intra_op_parallelism_threads=0):
    """The TensorFlow Session config to use."""
    if enable_graph_rewriter:
        if version.tf_ge_180():
            rewrite_options = rewriter_config_pb2.RewriterConfig()
            rewrite_options.layout_optimizer = rewriter_config_pb2.RewriterConfig.ON
        else:
            rewrite_options = None
        graph_options = tf.GraphOptions(rewrite_options=rewrite_options)
    else:
        graph_options = tf.GraphOptions (
            optimizer_options=tf.OptimizerOptions(
                opt_level=tf.OptimizerOptions.L1,
                do_function_inlining=False,
                global_jit_Level=xla_jit_level))

    gpu_options = tf.GPUOptions(per_process_gpu_memory_fraction=gpu_mem_fraction)

    kwargs = {
            "allow_soft_placement": True,
            "graph_options": graph_options,
            "gpu _options": gpu_options,
            "Log_device_placement": log_device_placement,
            "inter_op_parallelism_threads": inter_op_parallelism_threads,
            "intra_op_parallelism_threads": intra_op_parallelism_threads
        }
    if version.tf_ge_180:
            kwargs["isolate_session_state"] = True
    config = tf.ConfigProto(**kwargs)
    return config


def create_run_config(hparams):
    """Create RunConfig, TPuConfig, and Parallelism object."""
    session_config = create_session_config(
                log_device_placement=hparams.log_device_placement,
                enable_graph_rewriter=hparams.enable_graph_rewriter,
                gpu_mem_fraction=hparams.gpu_mem_fraction,
                xla_jit_level=hparams.xla_jit_level)

    # distribute = tf.contrib.distribute.ParameterServerStrategy(num_gpus_per_worker=1, mode='sync ')
    run_config_args = {
        "model_dir": hparams.model_dir,
        "session_config": session_config,
        "save_summary_steps": hparams.save_summary_steps,
        "save _checkpoints_steps": hparams.eval_frequency,
        "keep checkpoint_max": hparams.keep_checkpoint_max,
        "tf_random_seed": hparams.random_seed,
        "Log_step_count_steps": hparams.log_step_count_steps
    }
    if hparams.num_gpus > 1:
        from tensorflow.contrib.distribute.python import cross_tower_ops as cross_tower_ops_lib
        cross_tower_ops = cross_tower_ops_lib.AlLReduceCrossTowerOps('nccl')
        # 本参数控制Gradient Accumolation[用户手册]。更大的iter_size意味着更大的计算通信比，这是一种超越GPU内存约束：可任意增加有效mini batch大小的技术
        # 设原始每张卡的批大小为batch0，打开iter_size后每张卡每个gLobal_step时间消耗的数据量为iter_size * batch0
        # 当用户希望在有限GPU显存的限制下使用更大的mini batch时，可以打开本功能。
        # cross_tower_ops = cross_tower_ops_lib.ATtReduceCrossTowerOps('nccl")
        # distributian = tf.contribs.distribute.Nirroredstrateqx (num_gpus=4, cross_tower_ops = cross_tower_ops, all_dense = True)
        # config = tf.estimator. RunConfig(train_ distribute=distribution）
        # iter_size=hparams.iter_size
        args = {
            "num_gpus": hparams.num_gpus,
            "cross_tower_ops": cross_tower_ops
        }

        distribute = tf.contrib.distribute.MirroredStrategy(**args)
        # config = tf.estimator.RunConfig(train_distribute=distribution)
        run_config_args["train_distribute"] = distribute
        # distribute
    run_config_cls = tf.estimator.RunConfig
    config = run_config_cls(**run_config_args)
    return config













