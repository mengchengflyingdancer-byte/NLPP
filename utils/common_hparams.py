# coding=utf-8


from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

from utils.hparam import HParams
from utils import registry


@registry.register_hparams
def basic_hparams():
    return HParams(
        random_seed=9999,
        schedule='train',  # 默认train ，还包含eval、predict
        max_length=64,
        max_char_length=5,
        min_length=1,
        model_name='',
        problem='',
        vocab={},
        is_add_embedding_file=False,
        embedding_dim=100,
        # train params
        batch_size=128,
        num_epoch=200,
        save_best_model=True,
        prefetch_size=1024,
        # eval params
        eval_frequency=100,  # 迭代100次评估一次
        eval_start_step=100,  # 迭代100次后开始评估
        # optimizer params
        learning_rate_schedule='constant',  # learning_rate衰减策略
        learning_rate_constant=0.001,  # learning rate
        learning_rate_decay_steps=500,
        learning_rate_warmup_steps=0,
        learning_rate_decay_staircase=False,
        learning_rate_decay_rate=0.95,
        learning_rate_min=1e-6,

        initializer='uniform',
        initializer_gain=0.5,
        grad_clip=5.0,
        # early stops params
        early_stop_tollerance=1000,
        early_stop_tollerance_epoch=0,
        early_stop_metrics='',
        early_stop_metrics_min=False,

        batch_shuffle_size=1048576,
        # run config
        keep_checkpoint_max=2,
        log_device_placement=False,
        enable_graph_rewriter=True,
        gpu_mem_fraction=True,
        xla_jit_level=1,
        # file path config
        eval_file='',
        predict_file='',
        predict_out_file='',
        export_dir='',
        best_model_path='',
        vocab_file='',
        embedding_file='',
        augment_vocab_file='',
        label_file='',
        hparams_file='',
        num_shards=5,
        # preprocess
        unknow_label='unknow',
        tokenizer='default',
        do_lowercase=True,
        use_char=False,
        dynamic_padding=False,
        bucket_by_length=False,
        buckets_length=[5,10,15,20,30,50,100],
        # finetune
        finetune_strategy='identify'
    )
