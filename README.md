# 🎥 Multi-Camera System – Depth Estimation and Proximity Detection

## 📌 1. Project Overview

This project implements a **multi-camera computer vision system** combining deep learning and traditional computer vision techniques to estimate scene depth, track feature points, reconstruct 3D coordinates, and detect potentially dangerous objects located close to the cameras.

The system processes multiple video streams in parallel using Python multithreading. A convolutional neural network predicts depth maps, while camera calibration parameters are used to reconstruct 3D points from tracked image features.

When an object is detected within a predefined distance threshold, an event is generated and communicated to all camera processing threads.

## ✨ 2. Key Features

- 🎥 Multi-camera video processing
- 🧠 CNN-based depth estimation
- 🏗️ U-Net encoder-decoder architecture
- 🔄 Experimental ConvLSTM architecture
- 🎯 Feature point detection and tracking
- 🌊 Lucas-Kanade Optical Flow
- 🌐 Farneback Dense Optical Flow
- 📐 3D point reconstruction using camera calibration
- 📏 Euclidean distance calculation
- 🚨 Proximity detection with a 1-meter threshold
- ⚡ Parallel execution using Python threading
- 📡 Shared event communication between cameras

## 🛠️ 3. Technologies

| Technology | Purpose |
|---|---|
| 🐍 Python | Main programming language |
| 🔥 PyTorch | Deep learning and model training |
| 👁️ OpenCV | Video processing and computer vision |
| 🔢 NumPy | Numerical computations |
| 📊 Matplotlib | Visualization |
| 📂 h5py | Dataset loading |
| ⚡ ThreadPoolExecutor | Parallel execution |
| 📬 Python Queue | Inter-thread communication |

## 🏗️ 4. Project Architecture

The system follows a multi-stage processing pipeline:

```text
                🎥 VIDEO INPUT
                     |
          +----------+----------+
          |                     |
       CAMERA 1              CAMERA 2
          |                     |
          v                     v
    FRAME PROCESSING      FRAME PROCESSING
          |                     |
          +----------+----------+
                     |
                     v
              🧠 DEPTH ESTIMATION
                     |
                     v
              🎯 FEATURE TRACKING
                     |
                     v
              📐 3D RECONSTRUCTION
                     |
                     v
              📏 DISTANCE CALCULATION
                     |
                     v
              🚨 PROXIMITY DETECTION
                     |
              Distance < 1m?
                     |
              +------+------+
              |             |
             YES            NO
              |             |
              v             v
         EVENT QUEUE    CONTINUE
              |
              v
       🛑 STOP ALL CAMERAS
```

## 🧠 5. Deep Learning Architecture

The project explores multiple neural network architectures for depth estimation.

### 🏗️ U-Net

The U-Net architecture consists of three main components:

- **Encoder:** Extracts spatial features using convolutional layers and max pooling.
- **Bottleneck:** Processes high-level feature representations.
- **Decoder:** Reconstructs spatial resolution using transposed convolutions.

Skip connections combine encoder and decoder features to preserve spatial information.

### 💻 Model Implementation

```python
class DepthNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU()
        )

        self.pool1 = nn.MaxPool2d(2)

        self.encoder2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU()
        )

        self.pool2 = nn.MaxPool2d(2)

        self.bottle = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU()
        )

        self.up1 = nn.ConvTranspose2d(
            128, 64, kernel_size=2, stride=2
        )

        self.dec1 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU()
        )

        self.up2 = nn.ConvTranspose2d(
            64, 32, kernel_size=2, stride=2
        )

        self.dec2 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU()
        )

        self.final = nn.Conv2d(32, 1, 3, padding=1)

    def forward(self, x):
        out1 = self.encoder1(x)

        out2 = self.pool1(out1)
        out2 = self.encoder2(out2)

        out3 = self.pool2(out2)
        out3 = self.bottle(out3)

        out = torch.cat([self.up1(out3), out2], dim=1)
        out = self.dec1(out)

        out = torch.cat([self.up2(out), out1], dim=1)
        out = self.dec2(out)

        return self.final(out)
```

### 🔬 Additional Architectures

- `DepthNet1` – Basic encoder-decoder network.
- `DepthNet2` – Lightweight CNN architecture.
- `ConvLSTMCell` – Experimental recurrent convolutional architecture.

## 📂 6. Dataset

The project uses the **NYU Depth V2** dataset.

The dataset is stored in MATLAB `.mat` format and accessed using `h5py`.

```python
with h5py.File(file_path, "r") as f:
    images = torch.from_numpy(f['images'][:]).float()
    depths = torch.from_numpy(f['depths'][:]).float()

depths = depths.unsqueeze(1)

if images.max() > 1:
    images = images / 255.0
```

### Dataset Components

| Component | Description |
