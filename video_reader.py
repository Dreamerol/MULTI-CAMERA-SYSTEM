import numpy as np
import cv2 
import matplotlib.pyplot as plt
import os
from defogger import *
from abc import ABC, abstractmethod
import torch
from models import DepthNet
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

def pointsCandidates(prev_frame, new_frame):
    prev = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)  
    next = cv2.cvtColor(new_frame, cv2.COLOR_BGR2GRAY)  
    prevPts = cv2.goodFeaturesToTrack(prev, maxCorners=25, qualityLevel=0.1, minDistance=10)
    nextPts, status, err = cv2.calcOpticalFlowPyrLK(prev, next, prevPts, None)
    return nextPts

def EuclDist(point):
    print(point)
    return np.sqrt(np.sum(point*point))
    
def pointsTransformer(nextPts,depthMap, callbrDir):
    threeD_points = []
    for point in nextPts:
        y = int(point[0][0]) # column
        x = int(point[0][1]) # row
        Z = depthMap[0][0][x][y].item() # the format of the tensor is [B,C,H,W] .item() -> gets us the value behind the tensor
        cx, cy, fx, fy = callbrDir['cx'], callbrDir['cy'], callbrDir['fx'], callbrDir['fy']
        transformedPoint = [(x-cx)*Z/fx, (y-cy)*Z/fy, Z]
        threeD_points.append(transformedPoint)
    EuclDistances = np.linalg.norm(np.array(threeD_points), axis=1) # gets the distance to  the [x, y, z] point - axis=1 means find the norm per row/point/ 
    # vectorized_Eucl = np.vectorize(EuclDist) #np.vectorize is a function that returns another function                                                                        
    # EuclDistances = vectorized_Eucl(np.array(threeD_points)) # but it is applied on every element in the array
    
    sorted_indxs = np.argsort(EuclDistances) # we get the sorted indexes by distance
    EuclDistances = EuclDistances[sorted_indxs] # rearranges the elements by the given indexes
    threeD_points = np.array(threeD_points)[sorted_indxs] # so first we sort and get the indexes of the closest points so the point and the closest distance are mapped
    # array[indexes] - only works with numpy arays if we want to get the elements behind those indexes
    return threeD_points, EuclDistances

'''
A camera integrated class for each camera thread - in the initilization we pass 
the eventQueue where the messages from the processes will be stored we will have id
when we detect a closer point to know from each camera is the /danger object/, also we
will have the stop_event object - to check on each frame on all the therads whether the 
event 'close object' has occured on one on the processes
'''

class VideoReader:
    def __init__(self, video_res, out_res,model, eventQueue, id, stop_event, callibrationKit):
        self.video_res = video_res
        self.out_res = out_res
        self.model = model
        self.eventQueue = eventQueue
        self.id = id
        self.stop_event = stop_event
        self.callibrationKit = callibrationKit # a dictionary containing the callibration parameters
    
    def video_reader(self, gate_barrier):

        cap = cv2.VideoCapture(self.video_res)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) # frames per second
        fourcc = cv2.VideoWriter_fourcc(*"mp4v") # specifying the encoder

        writer = cv2.VideoWriter(
            self.out_res, fourcc, fps, (width, height)
        )

        ret, prev_frame = cap.read()
        h, w, c = prev_frame.shape

        def convertTensor(frame):
            tensor = torch.permute(torch.Tensor(frame), (2, 0, 1)) # we change the format to be C,H,W
            final = tensor.unsqueeze(0).cuda() # add one dimension for the batch size and transfer the data to the cuda device where is the model
            return final

        i = 0
        while(True):
            
            # here we check whether a thread has set the event - does the event/close object/ has occured 
            if self.stop_event.is_set():
                return
            
            ret, new_frame = cap.read()   
            if not ret:
                break
            print(i)
            gate_barrier.wait() # a semaphor to regulate the process of per frame of all threads to be at the same time
            # if one thread finished with the frameN-1 to wait till the other finishes with frameN-1 and perceed together to frameN
            result = self.frame_reader(prev_frame, new_frame)
            tensor = convertTensor(result/255.0)

            '''
            At first the stationary objects can be on less than 1 meter from us but the idea is to check
            when druing the movemnet if accidently the object has come closer to us
            so the point is to check after the first frame - so if a movement has occured
            it will be detected due to the huge decreasement of the depth map value per that pixel 
            '''

            with torch.no_grad(): 
                current = convertTensor(result/255.0)
                depthMap = self.model(current)
                # print(self.model)
                # print(depthMap)
                nextPts = pointsCandidates(prev_frame, new_frame) # OpenCV returns the points in the format [column, row]
                real_points, Edist = pointsTransformer(nextPts, depthMap, self.callibrationKit)
                # print(nextPts)
                # print(Edist)
                if np.any(Edist < 1):
                    indices = np.where(Edist < 1) # where retursn the indexes of the elements that satisfy given statement
                    # closePoints = real_points[indxs[indices]]
                    self.eventQueue.put(f"A close object to camera-{self.id} - points {real_points[0]}")
                    self.stop_event.set() # here the shared event semaphor is set - so the other threads on
                    # the next iteration will know the event happened
            
            # if i == 3:
            #     break
            # i += 1
            writer.write(result)
            prev_frame = new_frame
        cap.release()
        writer.release()  
       
    @abstractmethod
    def frame_reader(self, old, new):
        pass

class Defoggero(VideoReader):
    def frame_reader(self, frame, old_frame):
        return Defogger(frame).astype('uint8')


class OptFlow(VideoReader):
    def frame_reader(self, old_frame, new_frame):
        new = cv2.cvtColor(new_frame, cv2.COLOR_BGR2GRAY)
        prev = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
                        prev, new, None, pyr_scale=0.5, levels=4, 
                        winsize=5 ,iterations=100, poly_n=3, 
                        poly_sigma=1.2, flags=0          
                    )
                    
                    
        # ar[..., idx] -> means get all the elements of the 0th/1th slice of the last dimension
        # if magnitude > 1.5 -> means a movement is detected 
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1]) # gets the magnitude = sqrt(dx.dx + dy.dy) and angle per pixel
                    
        def convert(val, threshold):
            return (val > threshold) * 255
                    
        vectorized = np.vectorize(convert)
        mask = vectorized(magnitude, 1.5).astype('uint8')
                   
        final = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        return final

# q = queue.Queue()
# d = Defoggero("/home/users/mms00747/Downloads/out.mp4", "/home/users/mms00747/Downloads/out2.mp4", "/home/users/mms00747/loli/trained_model.pt", q)
# d.video_reader()
