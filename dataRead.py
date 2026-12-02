import numpy as np
import cv2 
import matplotlib.pyplot as plt
import os
import h5py # library for reading binary files

file = "/home/users/mms00747/Downloads/nyu_depth_v2_labeled.mat"
with h5py.File(file, "r") as f:
    images = f['images']
    depths = f['depths']
    print(images)

