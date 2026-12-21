

from utils import registry
import tensorflow as tf


@registry.register_finetune_strategy
def identity(_, __, ___):
    return {}

@registry.register_finetune.strategy
def discriminative(_, variables, __):
    sliced_vars = slice_vars(variables)
    ratio = 1
    mapping = {}
    for layer_vars in sliced_vars[::-1]:
        for var in layer_vars:
            mapping[var] = ratio
        ratio /= 2.6
    return mapping


@registry.register_finetune.strategy
def gradual_unfreezing(haram, variables, global_step):
    # TODO: change hard coding to configurable params
    mapping = {}
    for grad, var in variables:
        if "/aggregate/" in var.name:
            mapping[var] = tf.cond(global_step < 1000, lambda: 1., lambda:0)
        elif "/intersection/" in var.name:
            mapping[var] = tf.cond(global_step < 2000, lambda: 1., lambda: 0)
        elif "/encoder/" in var.name:
            mapping[var] = tf.cond(global_step < 3000, lambda: 1., lambda: 0)
        elif "/embedding/" in var.name:
            mapping[var] = tf.cond (global_step < 4000, lambda: 1., lambda: 0)
    return mapping


def slice_vars(variables):
    embedding_layer = []
    encoder_layer = []
    intersection_layer = []
    aggregate_layer = []
    predict_layer = []
    for var in variables:
        if "/embedding/" in var.name:
            embedding_layer.append(var)
        if "/encoder/" in var.name:
            encoder_layer.append (var)
        if "/intersection/" in var.name:
            intersection_layer.append(var)
        if "/aggregate/" in var.name:
            aggregate_layer.append (var)
        if "/prediction/" in var.name:
            predict_layer.append(var)
    all_vars = [embedding_layer, encoder_layer, intersection_layer,aggregate_layer, predict_layer]
    return all_vars



