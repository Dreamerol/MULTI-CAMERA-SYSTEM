import argparse
import json
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from video_reader import Defoggero
# trained_model.pt was saved from a script that defined DepthNet itself, so torch.load
# looks for the class here, in the main script - the import is needed even if it looks unused
from models import DepthNet

'''
We create a class for tracking the few cameras
videoRes -> there are all the resources/paths for each camera
eventQueue -> we need it to track if one of the camera processes
threads occurs a problem /too close object to the camera/ and we create 
one object which is shared through all the camera object
we integrate a camera class for our different cameras and all these objects
share a queue where they put messages and when all the threads have finished 
we read the messages and check whether a problem occured
All the objects must know per each frame whether an event has occured so 
we need to initialize the object outside the class and this instance will 
be passed to all VideoReader objects so will share the same event and each one 
will know about the other ones threads execution whether they set the event or not
'''
class Viewer:
    def __init__(self, videoRes, model_path, callibrationKitList, output_dir):
        self.videoRes = videoRes
        self.eventQueue = queue.Queue() # get messages from the threads
        self.stop_event = threading.Event() # an event shared object to track parallely all the threads and if something occures
                                            #then it would be sent to the other threads to stop the execution
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.load(model_path, weights_only=False, map_location=self.device) # we load the trained model from the given path which will be used from all the camera threads
        self.model.eval() # we only predict here, we do not train

        os.makedirs(output_dir, exist_ok=True)
        # we make a list of objects from all different cameras - each camera writes its own video
        self.defoggers = [
            Defoggero(v, os.path.join(output_dir, f"camera-{i}.mp4"), self.model, self.eventQueue, i,
                      self.stop_event, callibrationKitList[i], self.device)
            for i, v in enumerate(self.videoRes)
        ]

    def execute(self):
        N = len(self.videoRes) # here we get the number of the cameras
        gate_barrier = threading.Barrier(N) # regulates the frames to be processed parallely - if camera1 thread 
        # has finished before camera2 thread this acts as a barrier - waits until all the N threads have reached that point and lets them pass
        with ThreadPoolExecutor(max_workers=N) as executor:
            # here we start all the N threads at the same time
            tasks = [executor.submit(d.video_reader, gate_barrier) for d in self.defoggers]
        # the executor has waited for all the threads, so nobody writes in the queue anymore
        for task in tasks:
            task.result() # if a thread has failed, the error is shown here instead of being lost

        messages = []
        while not self.eventQueue.empty():
            messages.append(self.eventQueue.get())
        return messages


def loadCalibration(path, N):
    if path is None:
        return [None] * N # each camera uses approximate values
    with open(path, encoding="utf-8") as f:
        kits = json.load(f)
    if len(kits) != N:
        raise ValueError(f"{path} describes {len(kits)} cameras, but there are {N} videos")
    return kits


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Detect objects closer than 1 meter in several videos")
    parser.add_argument("videos", nargs="+", help="one video file per camera")
    parser.add_argument("--model", default=os.path.join(here, "trained_model.pt"))
    parser.add_argument("--calibration", help="JSON list with cx, cy, fx, fy in pixels for each camera")
    parser.add_argument("--output-dir", default="output")
    args = parser.parse_args()

    view = Viewer(args.videos, args.model, loadCalibration(args.calibration, len(args.videos)), args.output_dir)
    messages = view.execute()
    print("\n".join(messages) if messages else "No close objects were detected")
