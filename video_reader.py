from abc import ABC, abstractmethod
import math
import threading

import cv2 
import numpy as np
import torch

from defogger import Defogger

THRESHOLD = 1.0 # meters
MODEL_WIDTH, MODEL_HEIGHT = 640, 480 # the size of the NYU Depth V2 images the model was trained on

def pointsCandidates(prev_frame, new_frame):
    prev = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)  
    new = cv2.cvtColor(new_frame, cv2.COLOR_BGR2GRAY)  
    prevPts = cv2.goodFeaturesToTrack(prev, maxCorners=25, qualityLevel=0.1, minDistance=10)
    if prevPts is None: # for example a completely dark frame
        return np.empty((0, 1, 2), dtype=np.float32)
    nextPts, status, err = cv2.calcOpticalFlowPyrLK(prev, new, prevPts, None)
    return nextPts[status.flatten() == 1] # status is 1 only for the points which were found in the new frame

def approximateCalibration(width, height, field_of_view=60):
    '''
    Used only when the camera has not been calibrated - the center of the image and 
    a focal length for a usual horizontal field of view, all in pixels
    '''
    f = width / (2 * math.tan(math.radians(field_of_view) / 2))
    return {'cx': width / 2, 'cy': height / 2, 'fx': f, 'fy': f}

def estimateDepth(model, frame, device):
    '''
    The model must see the images as they were during the training:
    - RGB, while OpenCV reads BGR
    - 640x480, values between 0 and 1
    - h5py reads the MATLAB file with reversed dimensions, so the training images were [C,W,H] and not [C,H,W]
    '''
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (MODEL_WIDTH, MODEL_HEIGHT))
    tensor = torch.from_numpy(rgb).float() / 255.0
    tensor = tensor.permute(2, 1, 0).unsqueeze(0).to(device) # [H,W,C] -> [1,C,W,H]
    with torch.no_grad():
        depth = model(tensor)[0][0].cpu().numpy() # [W,H]
    depth = np.ascontiguousarray(depth.T) # back to [H,W]
    return cv2.resize(depth, (width, height)) # one depth value for each pixel of the original frame

def pointsTransformer(nextPts, depthMap, callbrDir):
    height, width = depthMap.shape
    cx, cy, fx, fy = callbrDir['cx'], callbrDir['cy'], callbrDir['fx'], callbrDir['fy']
    threeD_points = []
    for point in nextPts:
        x = math.floor(point[0][0]) # column
        y = math.floor(point[0][1]) # row
        if not (0 <= x < width and 0 <= y < height): # the point has left the image
            continue
        Z = float(depthMap[y][x])
        if Z <= 0: # the model has no meaningful depth here
            continue
        threeD_points.append([(x-cx)*Z/fx, (y-cy)*Z/fy, Z])
    threeD_points = np.array(threeD_points, dtype=float).reshape(-1, 3)
    EuclDistances = np.linalg.norm(threeD_points, axis=1) # gets the distance to  the [x, y, z] point - axis=1 means find the norm per row/point/ 
    
    sorted_indxs = np.argsort(EuclDistances) # we get the sorted indexes by distance
    # array[indexes] - only works with numpy arrays if we want to get the elements behind those indexes
    # so the first point is the closest one and the point and its distance are mapped
    return threeD_points[sorted_indxs], EuclDistances[sorted_indxs]

'''
A camera integrated class for each camera thread - in the initilization we pass 
the eventQueue where the messages from the processes will be stored we will have id
when we detect a closer point to know from each camera is the /danger object/, also we
will have the stop_event object - to check on each frame on all the therads whether the 
event 'close object' has occured on one on the processes
'''

class VideoReader(ABC):
    def __init__(self, video_res, out_res, model, eventQueue, id, stop_event, callibrationKit, device):
        self.video_res = video_res
        self.out_res = out_res
        self.model = model
        self.eventQueue = eventQueue
        self.id = id
        self.stop_event = stop_event
        self.callibrationKit = callibrationKit # a dictionary containing the callibration parameters in pixels
        self.device = device
    
    def video_reader(self, gate_barrier):
        try:
            self.process_video(gate_barrier)
        except Exception:
            self.stop_event.set() # one camera has failed - the others must not go on alone
            raise
        finally:
            # this camera will not come to the barrier anymore - without abort() the others would wait for it forever
            gate_barrier.abort()

    def process_video(self, gate_barrier):
        cap = cv2.VideoCapture(self.video_res)
        writer = None
        try:
            ret, prev_frame = cap.read()
            if not ret:
                raise RuntimeError(f"Camera-{self.id}: cannot read {self.video_res}")
            height, width = prev_frame.shape[:2]
            fps = cap.get(cv2.CAP_PROP_FPS) # frames per second
            fourcc = cv2.VideoWriter_fourcc(*"mp4v") # specifying the encoder
            writer = cv2.VideoWriter(self.out_res, fourcc, fps, (width, height))

            if self.callibrationKit is None:
                print(f"Camera-{self.id}: no calibration, the distances are approximate")
                self.callibrationKit = approximateCalibration(width, height)

            while True:
                # here we check whether a thread has set the event - does the event/close object/ has occured 
                if self.stop_event.is_set():
                    return

                ret, new_frame = cap.read()   
                if not ret:
                    return
                try:
                    gate_barrier.wait() # all the threads process the same frame at the same time
                    # if one thread has finished with frameN-1 it waits till the others finish with frameN-1 and they proceed together to frameN
                except threading.BrokenBarrierError:
                    pass # another camera has finished, so we go on without waiting for it

                result = self.frame_reader(prev_frame, new_frame)
                depthMap = estimateDepth(self.model, result, self.device)
                nextPts = pointsCandidates(prev_frame, new_frame) # OpenCV returns the points in the format [column, row]
                real_points, Edist = pointsTransformer(nextPts, depthMap, self.callibrationKit)

                writer.write(result)
                if np.any(Edist < THRESHOLD):
                    # the points are sorted, so the first one is the closest
                    self.eventQueue.put(f"A close object to camera-{self.id} - {Edist[0]:.2f} m, point {np.round(real_points[0], 2).tolist()}")
                    self.stop_event.set() # here the shared event is set - so the other threads on
                    # the next iteration will know the event happened
                prev_frame = new_frame
        finally:
            cap.release()
            if writer is not None:
                writer.release()  
       
    @abstractmethod
    def frame_reader(self, old_frame, new_frame):
        pass

class Defoggero(VideoReader):
    def frame_reader(self, old_frame, new_frame):
        return Defogger(new_frame).astype('uint8')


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
