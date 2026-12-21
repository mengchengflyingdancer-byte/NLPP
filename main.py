# This is a sample Python script.

# Press ⌃R to execute it or replace it with your code.
# Press Double ⇧ to search everywhere for classes, files, tool windows, actions, and settings.

# def print_hi(name):
#     # Use a breakpoint in the code line below to debug your script.
#     print(f'Hi, {name}')  # Press ⌘F8 to toggle the breakpoint.

# import tensorflow as tf
# # Press the green button in the gutter to run the script.
# if __name__ == '__main__':
#     # print_hi('PyCharm')
#     print(tf.__version__)
#
#
#     def fib(n):
#         a, b = 1, 1
#         while True:
#             if a == n:
#                 return a
#             yield a
#             a, b = b, a + b
#
#
#     cc = fib(5)
#     for i in cc:
#         print(i)
#     print('---------------')
#     for i in cc(5):
#         print(i)

        # See PyCharm help at https://www.jetbrains.com/help/pycharm/

from utils import common_hparams
from utils import registry

import numpy as np

import torch

print(torch.version.__version__)




# cc = common_hparams.basic_hparams()
# print(cc)

# print(registry.hparams('basic_hparams'))

#
# m1 = {'A':1, 'B':2}
# m2 = {'A':1, 'B':3}
#
# print(m1==m2)


# ss = [2,5,8,3, 9]
#
#
# def seq_len(nums):
#     start = 0
#     max_len = 0
#     while start < (len(nums)-max_len):
#         count = 1



























