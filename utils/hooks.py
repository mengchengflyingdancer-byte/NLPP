from tensorflow.python.platform import tf_logging as logging
import tensorflow as tf
import numpy as np

class CheckpointSaverHook(tf.train.CheckpointSaverHook):
    def __init__(self,
                 checkpoint_dir,
                 save_secs=None,
                 save_steps=None,
                 saver=None,
                 checkpoint_basename="model.ckpt",
                 scaffold=None,
                 listeners=None,
                 steps_per_run=1,
                 save_start_step=1):
        kwargs = {
            "checkpoint_dir":checkpoint_dir,
            "save_secs":save_secs,
            "save_steps":save_steps,
            "saver":saver,
            "checkpoint_basename": checkpoint_basename,
            "scaffold": scaffold,
            "Listeners": listeners }
        self._steps_per_run = steps_per_run
        super (CheckpointSaverHook, self).__init__(**kwargs)
        self._save_start_step = save_start_step or save_steps

    def begin(self):
        super(CheckpointSaverHook, self).begin()
        self._timer.update_last_triggered_step(0)

    def after_run(self, run_context, run_values):
        stale_global_step = run_values.results
        if self._timer.should_trigger_for_step(
                stale_global_step + self._steps_per_run):
            # get the real value after train op.
            global_step = run_context.session.run(self._global_step_tensor)
            if self._timer.should_trigger_for_step(global_step) and global_step >= self._save_start_step:
                self._timer.update_last_triggered_step(global_step)
                self._save(run_context.session, global_step)


class LoggingTensorHook(tf.train.LoggingTensorHook):
    def __init__(self, tensors, every_n_iter=None, every_n_secs=None,
                        at_end=False, formatter=None):
        super (LoggingTensorHook, self).__init__(tensors, every_n_iter, every_n_secs, at_end, formatter)

    def _log_tensors(self, tensor_values):
        original = np.get_printoptions()
        np.set_printoptions(suppress=True)
        elapsed_secs,_ = self._timer.update_last_triggered_step(self._iter_count)
        if self._formatter:
            logging.warn(self._formatter(tensor_values))
        else:
            stats = []
            for tag in self._tag_order:
                stats.append("%s = %s" % (tag, tensor_values[tag]))
            if elapsed_secs is not None:
                logging.warn("%s (%.3f sec)", ", ".join(stats), elapsed_secs)
            else:
                logging.warn("%s", ", ".join(stats))
        np.set_printoptions(**original)



class PrintVariableHook(tf.train.SessionRunHook):
    def __init__(self):
        pass

    def after_create_sessien(self, session, coord):
        num_vars = int(np.sum([np.prod(v.shape.as_list()) for v in tf.trainable_variables()]))
        emb_vars = int(np.sum([np.prod(v.shape.as_list())
                               for v in tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES) if "embedding" in v.name]))
        tf.logging.warn('Trainable variables: {:,}'.format (num_vars))
        tf.logging.warn('Trainable variables (exclude embeddings): {:,}'.format(num_vars - emb_vars))
        for var in tf.trainable_variables():
            print(var)


class InstanceNumEstimateHook(tf.train.SessionRunHook):
    def __init__(self, prefix_info, batch_size):
        self.step = 0
        self.batch_size = batch_size
        self.prefix_info = prefix_info

    def after_run(self,
                 run_context, # pylint: disable=unused-argument
                 run_values):
        self.step += 1
        total_num = self.step * self.batch_size
        logging.info("%s step %d process num %d", self.prefix_info, self.step, total_num)