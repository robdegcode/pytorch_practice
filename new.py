import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import timm

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#random_image_size_tensor = torch.rand(size=(224, 224, 3))
#print(random_image_size_tensor.shape, random_image_size_tensor.ndim) 

one_to_ten = torch.arange(start=0,end=10, step=1)

#ten_zeroes = torch.zeros_like(input=one_to_ten)

float_32_tensor = torch.tensor([3.0, 6.0, 9.0], 
                               dtype=None,  #datatype tensor is
                               device=None, #
                               requires_grad=False)

#print(float_32_tensor.dtype)

float_16_tensor = float_32_tensor.type(torch.float16)

print(float_32_tensor * float_16_tensor)


some_tensor = torch.rand(3, 4)

print(some_tensor, f"Dtype: {some_tensor.dtype}", f"Shape: {some_tensor.size}")



   

