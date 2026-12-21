import tensorflow as tf


def log_info(msg):
    tf.logging.info(msg)

def log_warn(msg) :
    tf.logging.warn (msg)

def log_error (msg):
    tf.logging.error(msg)

def info(msg):
    log_info(msg)

def warn(msg) :
    log_warn(msg)

def error (msg) :
    log_error(msg)