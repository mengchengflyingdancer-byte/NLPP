#!usr/bin/env python
# encoding: utf-8
"""
全局变量管理
global variable manager
"""

def init():
    global _global_dict
    _global_dict = {}

def put(key, value):
    """
    define a var
    """
    _global_dict[key] = value


def put_if_not_exists(key, value):
    if key not in _global_dict:
        _global_dict[key] = value

def clear():
    raw_embedding = get('raw_embedding' )
    _global_dict.clear()
    if raw_embedding is not None:
        _global_dict['raw_embedding'] = raw_embedding

def pop (key):
    if key  in _global_dict:
        return _global_dict.pop(key)
    return None

def get(key, default_value=None):
    try:
        return _global_dict[key]
    except KeyError:
        return default_value