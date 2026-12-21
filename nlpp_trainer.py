#!/usr/bin/env python
# encoding:utf-8

"""
1、train
    python nlpp_trainer.py  --hparams_set {params_set_name}  --hp_problem {problem_name} --output_dir {output_dir} --hp_schedule train
"""

from utils.hparams_lib import create_hparams
from utils.train_lib import create_experiment_fn

import tensorflow as tf

flags = tf.flags
FLAGS = flags.FLAGS
flags.DEFINE_string('hparams_set', None, '参数名称Hparams，原子模型参数、预处理参数等均在这里面，业务模型名称')
flags.DEFINE_string('hparams', '', 'main命令行参数')
flags.DEFINE_string('hparams_file', None, '参数文件，json格式')
flags.DEFINE_string('data_dir', None, '数据存放地址')
flags.DEFINE_string('output_dir', None, '模型输出目录/output')
flags.DEFINE_string('log_level', 'info', 'info/warn/error')
flags.DEFINE_integer('random_seed', 9999, '随机种子')


def set_hparams_from_args(args):
    """
    解析命令行参数输入，前缀 --hp_开头 合并到hparams中
    :param args:
    :return:
    """
    if not args:
        return
    hp_prefix = '--hp_'
    hp_len = len(hp_prefix)

    pairs = []
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith(hp_prefix):
            value = args[i + 1] if (i + 1) < len(args) else ""
            pairs.append((arg[hp_len:], value))
            i += 2
        else:
            tf.logging.warn('not startwith --hp_ arg is {}'.format(arg))
            i += 1
    hparams_str = '|'.join(['{}={}'.format(k, v) for k, v in pairs])
    if FLAGS.hparams:
        hparams_str = '|' + hparams_str
    FLAGS.hparams += hparams_str
    print('FLAGS.hparams is {}'.format(FLAGS.hparams))


def main(argv):
    if argv:
        print('命令行参数是：')
        print(argv[1:])
    # 1 解析 --hp_前缀开头的参数，并合并是hparams
    set_hparams_from_args(argv[1:])
    # 2 合并参数 优先级 argv > FLAGS.hparams > FLAGS.hparams_file > FLAGS.hparams_set
    hparams = create_hparams(FLAGS.hparams, hparams_set=FLAGS.hparams_set,
                   hparams_file=FLAGS.hparams_file,
                   output_dir=FLAGS.output_dir,
                   data_dir=FLAGS.data_dir)
    # 3、产生训练集、测评集、词典等信息
    # 4、创建试验(实验中包含模型、数据的输入输出)
    exp_fn = create_experiment_fn()

    # 5、根据输入指令运行试验






    print(hparams)


if __name__ == '__main__':
    flags.mark_flag_as_required('hparams_set')
    flags.mark_flag_as_required('output_dir')
    tf.app.run(main)
    setattr(FLAGS, 'hparams', '')
