'''
Starts the real program with two short generated videos of different length.
It shows that the program runs to the end, not that the distances are accurate.
'''
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from convLSTM import ConvLSTMCell
from models import Decoder, DepthNet1, DepthNet2, Encoder


def make_video(path, frames, seed):
    # colored squares which move to the right
    rng = np.random.default_rng(seed)
    squares = [(int(x), int(y), rng.integers(60, 255, 3).tolist())
               for x, y in zip(rng.integers(20, 500, 12), rng.integers(20, 400, 12))]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
    assert writer.isOpened(), "the test video cannot be written"
    for i in range(frames):
        frame = np.full((480, 640, 3), 40, np.uint8)
        for x, y, color in squares:
            cv2.rectangle(frame, (x + 3 * i, y), (x + 3 * i + 50, y + 50), color, -1)
        writer.write(frame)
    writer.release()


def count_frames(path):
    cap = cv2.VideoCapture(path)
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def check_program():
    with tempfile.TemporaryDirectory() as folder:
        lengths = [6, 10]
        videos = [os.path.join(folder, f"video{i + 1}.mp4") for i in range(len(lengths))]
        for i, (video, length) in enumerate(zip(videos, lengths)):
            make_video(video, length, seed=i)
        output = os.path.join(folder, "output")
        result = subprocess.run(
            [sys.executable, os.path.join(ROOT, "main.py"), *videos, "--output-dir", output],
            capture_output=True, text=True, timeout=600)
        print(result.stdout, result.stderr, sep="\n")
        assert result.returncode == 0, "the program has failed"

        written = [count_frames(os.path.join(output, f"camera-{i}.mp4")) for i in range(len(lengths))]
        print("frames written for each camera:", written)
        if "No close objects were detected" in result.stdout:
            assert written == [n - 1 for n in lengths] # the first frame is only used for comparison
        else:
            assert "A close object to camera-" in result.stdout
            assert all(n >= 1 for n in written)


def check_experimental_networks():
    # they are not trained, so only the shapes are checked
    image = torch.rand(1, 3, 48, 64)
    with torch.no_grad():
        assert DepthNet1(Encoder(), Decoder())(image).shape == (1, 1, 48, 64)
        assert DepthNet2()(image).shape == (1, 1, 48, 64)
        state = torch.zeros(1, 8, 48, 64)
        H, C, depth = ConvLSTMCell(3, 8, (48, 64))(image, state, state)
        assert H.shape == C.shape == (1, 8, 48, 64)
        assert depth.shape == (1, 1, 48, 64)


if __name__ == "__main__":
    check_experimental_networks()
    check_program()
    print("All checks passed")
