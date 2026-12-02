import numpy as np
import cv2 as cv2
import torch
import matplotlib.pyplot as plt
import torch.nn as nn
import h5py # library for reading binary files
import torch.optim as optim
import torch.nn.functional as F

'''
LSTM nets will have context from the previous states and movements
LSTM -Long-Short Term Memory - we have cell state which keeps the essential information from all the previous states
and the hidden state which keeps information from the current state
Long Term Memory - cell state
Short Term Memory - hidden state
'''

class ConvLSTMCell(nn.Module):
    def __init__(self, inCh, outCh, frame_size):
        super().__init__()
        self.inCh = inCh
        self.outCh = outCh

        self.conv = nn.Conv2d(
            in_channels=inCh + outCh,
            out_channels= 4 * outCh,
            kernel_size=3,
            padding=1
        )

        self.Wi = nn.Parameter(torch.Tensor(outCh, *frame_size))
        self.Wf = nn.Parameter(torch.Tensor(outCh, *frame_size))
        self.Wo = nn.Parameter(torch.Tensor(outCh, *frame_size))

        self.conv_final = nn.Conv2d(in_channels=3, out_channels=1, kernel_size=3, padding=1)

    def forward(self, X, H_prev, C_prev):
        i_gate,f_gate,C_new, o_gate, = torch.chunk(self.conv(torch.cat([X, H_prev], dim=1)), chunks=4, dim=1)
        
        '''
        torch.chunk - divides the struct by given dimension and the number of chunks - it will separate the channels by 4
        i_gate - it tells us which information from the current state to keep 
        f_gate - decides which information from previous state/Cprev/ to keep
        c_new - the new information from the current cell state
        o_gate - decides what part of the information of the current state to be passed to the hidden state
        '''
        
        input_gate = torch.sigmoid(self.Wi * C_new + i_gate)
        forget_gate = torch.sigmoid(self.Wf * C_new + f_gate)

        C = forget_gate * C_prev + input_gate * torch.relu(C_new)
        output_gate = torch.sigmoid(self.Wo * C + o_gate)
        H = output_gate * torch.relu(C)
        depthMap = self.conv_final(H)
      
        return H, C, depthMap 

class ConvLSTM(nn.Module):
    def __init__(self, inCh, outCh, kernel_size, padding):
        super(ConvLSTM).__init__()
        self.inCh = inCh
        self.outCh = outCh

    def forward(self, X):
        ConvLSTM()
        




