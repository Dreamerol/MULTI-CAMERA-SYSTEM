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
|---|---|
| `images` | RGB images |
| `depths` | Ground-truth depth maps |

## 🏋️ 7. Model Training

The implemented training function uses:

- **Loss function:** Mean Squared Error (MSE)
- **Optimizer:** Adam
- **Learning rate:** `0.0001`
- **Training epochs:** `50`

```python
criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.0001
)

for epoch in range(50):
    total_loss = 0.0

    for x, y in zip(images, depths):
        x = x.unsqueeze(0).to(device)
        y = y.unsqueeze(0).to(device)

        optimizer.zero_grad()

        prediction = model(x)

        loss = criterion(y, prediction)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}: {total_loss / len(images):.3f}")
```

The model is saved using:

```python
torch.save(model, model_path)
```

## 🎯 8. Feature Tracking and Optical Flow

The system uses OpenCV to identify and track feature points between consecutive frames.

### Good Features to Track

```python
prevPts = cv2.goodFeaturesToTrack(
    prev,
    maxCorners=25,
    qualityLevel=0.1,
    minDistance=10
)
```

### Lucas-Kanade Optical Flow

```python
nextPts, status, err = cv2.calcOpticalFlowPyrLK(
    prev,
    next,
    prevPts,
    None
)
```

### Farneback Optical Flow

Dense optical flow is also implemented to estimate pixel-level movement between consecutive frames.

```python
flow = cv2.calcOpticalFlowFarneback(
    prev,
    new,
    None,
    pyr_scale=0.5,
    levels=4,
    winsize=5,
    iterations=100,
    poly_n=3,
    poly_sigma=1.2,
    flags=0
)
```

## 📐 9. 3D Point Reconstruction

Tracked 2D image points are transformed into 3D coordinates using the predicted depth map and camera calibration parameters.

The transformation is based on:

```python
X = (x - cx) * Z / fx
Y = (y - cy) * Z / fy
Z = depthMap[0][0][x][y]
```

The Euclidean distance is calculated as:

```python
distance = np.linalg.norm(
    np.array(threeD_points),
    axis=1
)
```

The points are sorted according to their distance from the camera.

## 🚨 10. Proximity Detection

The system uses a distance threshold of **1 meter**.

```python
if np.any(Edist < 1):
    self.eventQueue.put(
        f"A close object to camera-{self.id}"
    )

    self.stop_event.set()
```

When a close point is detected, the system:

1. 🚨 Generates a detection message.
2. 📬 Sends the message through the shared queue.
3. 🛑 Activates the shared stopping event.
4. 📡 Notifies the other camera processing threads through the shared event mechanism.

## ⚡ 11. Multi-Camera Processing

Multiple camera streams are processed concurrently using Python threading.

```python
gate_barrier = threading.Barrier(N)

with ThreadPoolExecutor(max_workers=N) as executor:
    for i in range(N):
        executor.submit(
            self.defoggers[i].video_reader,
            gate_barrier
        )
```

The implementation uses:

- `ThreadPoolExecutor` for parallel execution.
- `threading.Barrier` for frame synchronization.
- `queue.Queue` for sharing detection messages.
- `threading.Event` for communication between camera threads.

Each camera has individual calibration parameters, while sharing the same trained model and event management mechanisms.

## 📦 12. Installation

Clone the repository:

```bash
git clone <repository-url>
cd MULTI-CAMERA-SYSTEM
```

Install the dependencies:

```bash
pip install numpy opencv-python matplotlib torch h5py
```

For GPU acceleration, install a PyTorch version compatible with your CUDA environment.

## ▶️ 13. Running the Project

Configure the following parameters in the main application:

- 🎥 Input video paths.
- 🎬 Output video paths.
- 🧠 Trained model checkpoint.
- 📷 Camera calibration parameters.

Then execute:

```bash
python main.py
```

> **Note:** The current implementation contains local file paths that need to be adapted to the target environment.

## 📁 14. Repository Structure

```text
MULTI-CAMERA-SYSTEM/
│
├── best_depth.py
├── convLSTM.py
├── dataLoader.py
├── main.py
├── metrics.py
├── small_model.pth
├── trained_model.pth
├── video_reader.py
├── ...
│
└── README.md
```

## 🔮 15. Future Improvements

- 🎯 Improve depth estimation accuracy.
- 🔄 Extend temporal modeling with ConvLSTM.
- 📷 Support additional camera streams.
- 📐 Improve 3D reconstruction.
- 🚨 Enhance object tracking and proximity detection.
- 📊 Add quantitative depth estimation evaluation.
- ⚡ Optimize multi-threaded video processing.

---

## 🚧 Project Status

**Under Development**

More features, improvements, and documentation will be added as the project evolves.

---



<br>
<br>

















<h2 align="center">⭐ Explore repos & star what you find interesting</h2>








<div align="center">

<p style="font-size:10px; line-height:1.6; letter-spacing:0.2px;">



Mihaela Koseva (Михаела Косева) • Sofia University • SMG (СМГ) • Sofia • AI Engineer • Software Engineer • Applied Machine Learning • Deep Learning • Neural Networks • Model Optimization • Computer Vision • Image Processing • OpenCV • Object Detection • Data Science • LLMs • Python • C++ • Java • SQL • PyTorch • TensorFlow • Scikit-learn • Pandas • NumPy • ETL • Data Modeling • Data Systems & APIs • MLOps • Git • GitHub: Dreamerol • github.com/Dreamerol
</p>

<p style="font-size:10px; opacity:0.7;">
© 2026 Mihaela Koseva (Михаела Косева) • Софийски университет • Original portfolio design.
</p>

<p style="font-size:10px; opacity:0.7;">
🔗 Explore on GitHub:
<a href="https://github.com/Dreamerol">Mihaela Koseva (Михаела Косева) • Software Engineer • AI • ML • Dreamerol</a>
</p>

</div>











<br><br><br><br>









<div align="center">
  <a href="https://dreamerol.github.io/MIHAELA-KOSEVA-AI/" target="_blank">
    <img    src="https://raw.githubusercontent.com/Dreamerol/CARDFOLIO/194ea60b35925673c3bc9d2712689009000d0bc0/MIHAELA%20KOSEVA%20CS%20dolen3.jpg"
      width="100%"
      alt="Mihaela Koseva (Михаела Косева) • Sofia University (Софийски университет) • Software Engineering • AI Engineer • Applied Machine Learning • Data Science • Software Engineer • Backend Engineer • REST APIs • Python • C++ • Java • SQL • Mihaela Koseva (Михаела Косева) • Sofia University (Софийски университет), Sofia"
    />
  </a>
</div>










<br><br><br><br>











<table align="center" cellspacing="0" cellpadding="2">
<tr>

<td>
<a href="https://www.linkedin.com/in/mihaela-koseva-software-engineer" target="_blank">
<img src="https://raw.githubusercontent.com/Dreamerol/Dreamerol/main/Butoni%20LINKEDIN.png" height="130"
alt="Mihaela Koseva (Михаела Косева), Sofia University (Софийски университет), Sofia, Software Engineering, AI Engineer, Applied Machine Learning, Data Science, Software Engineer, Backend Engineer, REST APIs, Python, C++, Java, SQL"
/>
</a>
</td>


<td>
<a href="https://github.com/Dreamerol" target="_blank">
<img src="https://raw.githubusercontent.com/Dreamerol/Dreamerol/main/Butoni%20GITHUB.png" height="130"
alt="Mihaela Koseva (Михаела Косева), Sofia University (Софийски университет), Software Engineering, Sofia, AI Engineer, Applied Machine Learning, Data Science, Software Engineer, Backend Engineer, REST APIs, Python, C++, Java, SQL"
/>
</a>
</td>


<td>
<a href="https://github.com/Dreamerol/PORTFOLIO" target="_blank">
<img src="https://raw.githubusercontent.com/Dreamerol/Dreamerol/main/Butoni%20PORTFOLIO.png" height="130"
alt="Mihaela Koseva (Михаела Косева), Sofia University (Софийски университет), Sofia, Software Engineering, AI Engineer, Applied Machine Learning, Data Science, Software Engineer, Backend Engineer, REST APIs, Python, C++, Java, SQL"
/>
</a>
</td>



<td>
<a href="https://github.com/Dreamerol/ALLSTATS" target="_blank">
<img src="https://raw.githubusercontent.com/Dreamerol/Dreamerol/main/Butoni%20STATS.png" height="130"
alt="Mihaela Koseva (Михаела Косева), Sofia University (Софийски университет), Sofia, Software Engineering, AI Engineer, Applied Machine Learning, Data Science, Software Engineer, Backend Engineer, REST APIs, Python, C++, Java, SQL">
</a>
</td>



<td>
<a href="https://github.com/Dreamerol/RESUME" target="_blank">
<img src="https://raw.githubusercontent.com/Dreamerol/Dreamerol/main/Butoni%20RESUME.png" height="130"
alt="Mihaela Koseva (Михаела Косева), Sofia University (Софийски университет), Sofia, Software Engineering, AI Engineer, Applied Machine Learning, Data Science, Software Engineer, Backend Engineer, REST APIs, Python, C++, Java, SQL"
/>
</a>
</td>

</tr>
</table>










<br><br><br>









