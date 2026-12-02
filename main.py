import numpy as np
import cv2 
import matplotlib.pyplot as plt
import os
import threading
import queue
from concurrent.futures import ThreadPoolExecutor
from video_reader import VideoReader, Defoggero, OptFlow
from models import *
from models import DepthNet

'''
We create a class for tracking the few cameras
videoRes -> there are all the resources/paths for each camera
eventQueue -> we need it to track if one of the camera processes
threads occurs a problem /too close object to the camera/ and we create 
one object which is shared through all the camera object
we integrate a camera class for our different cameras and all these objects
share a queue where they put messages and then when we call queue.get 
we can receive the message and check whether a problem occured
All the objects must know per each frame whether an veent has occured so 
we need to initizalize the object outside the class and this instance will 
be passed to all VideoReader objects  so will share the same semaphor and each one 
will know about the other ones threads execution whether they set the event or not
'''
class Viewer:
    def __init__(self, videoRes, model_path, callibrationKitList):
        self.videoRes = videoRes
        self.eventQueue = queue.Queue() # get messages from the threads
        self.stop_event = threading.Event() # an event shared object to track parallely all the threads and if something occures
                                            #then it would be sent to the other threads to stop the execution
        self.callibrationKit = callibrationKitList
        self.model = torch.load(model_path, weights_only=False, map_location='cuda') # we load the trained model from the given path which will be used from all the camera threads
        self.defoggers = [Defoggero(v, "/home/users/mms00747/Downloads/out2.mp4", self.model, self.eventQueue, i, self.stop_event, callibrationKitList[i]) for i, v in enumerate(self.videoRes)]
        # we make a list of objects from all diffrenet camera/ and instances of an integrated camera class/ 

    def execute(self):
        N = len(self.videoRes) # here we get the number of 
        gate_barrier = threading.Barrier(N) # a semaphor to regulate all the frames to be processed parallely if camera1 thread 
        # has finished before camera2 thread this acts as a barrier - waits until all the N processes have reached that endpoint and pass them
        with ThreadPoolExecutor(max_workers=N) as executor:
            for i in range(len(self.videoRes)): # stores the worker threads and submit tasks to the threads to execute
                executor.submit(self.defoggers[i].video_reader, gate_barrier) # here we start the processes all the N threads at the same time
        # we get the message from the threads' executions
        print(self.eventQueue.get())


callibrationKitList = [{'cx' : 0.5, 'cy': 0.6, 'fx': 0.7, 'fy': 1}, {'cx' : 0.4, 'cy': 0.63, 'fx': 0.7, 'fy': 1.2}]
videoRes = ["/home/users/mms00747/Downloads/lol.mp4", "/home/users/mms00747/Downloads/out.mp4"]
m_path = "/home/users/mms00747/loli/small_model.pt"
view = Viewer(videoRes, m_path, callibrationKitList)
view.execute()

