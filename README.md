






<div align="center">

<a href="https://dreamerol.github.io/MIHAELA-KOSEVA-AI/">
  <img 
    src="https://raw.githubusercontent.com/Dreamerol/MULTI-CAMERA-SYSTEM/fc2c158a6a812838005e2fd049d2db1d44a0660c/MIHAELA%20KOSEVA%20-%20MULTI%20CAMERA.jpg"
    width="100%"
    alt="Mihaela Koseva (Михаела Косева), Sofia University (Софийски университет), Software Engineering, AI Engineer, Applied Machine Learning, Data Science, Software Engineer, Backend Engineer, REST APIs, Python, C++, Java, SQL, Mihaela Koseva (Михаела Косева), Sofia University (Софийски университет), Sofia "
  />
</a>

</div>



<br>
<br>






<div align="center">

<a href="https://github.com/Dreamerol/AI-STUDIO">

<img
src="https://raw.githubusercontent.com/Dreamerol/Dreamerol/main/mihaela%20koseva-PYTHON-22.jpg"
width="100%"
alt="Mihaela Koseva (Михаела Косева) • Sofia University (Софийски университет) • SMG (СМГ) • Sofia • GitHub: Dreamerol • github.com/Dreamerol • LinkedIn: Mihaela Koseva • Software Engineering • AI Engineer • Applied Machine Learning • Data Science • Python • C++ • Java • SQL • Mihaela Koseva (Михаела Косева)"
/>

</a>

</div>





<div align="center">



<table>
<tr>

<td align="center" width="12%">
<span style="font-size:1.55em;">🌐</span><br>
<span style="font-size:1.4em;"><a href="https://dreamerol.github.io/MIHAELA-KOSEVA-AI/">𝗪𝗘𝗕𝗦𝗜𝗧𝗘</a></span>
</td>


<td align="center"><span style="font-size:1.3em;">│</span></td>

<td align="center" width="12%">
<span style="font-size:1.55em;">⚛️</span><br>
<span style="font-size:1.4em;"><a href="https://github.com/Dreamerol/AI-STUDIO">𝗔𝗜𝗦𝗧𝗨𝗗𝗜𝗢</a></span>
</td>


<td align="center"><span style="font-size:1.3em;">│</span></td>

<td align="center" width="12%">
<span style="font-size:1.55em;">🟢</span><br>
<span style="font-size:1.4em;"><a href="https://github.com/Dreamerol/PORTFOLIO">𝗣𝗢𝗥𝗧𝗙𝗢𝗟𝗜𝗢</a></span>
</td>

<td align="center"><span style="font-size:1.3em;">│</span></td>

<td align="center" width="12%">
<span style="font-size:1.55em;">🧩</span><br>
<span style="font-size:1.4em;"><a href="https://github.com/Dreamerol/CARDFOLIO">𝗥𝗘𝗣𝗢𝗦</a></span>
</td>

<td align="center"><span style="font-size:1.3em;">│</span></td>

<td align="center" width="12%">
<span style="font-size:1.55em;">📊</span><br>
<span style="font-size:1.4em;"><a href="https://github.com/Dreamerol/ALLSTATS">𝗦𝗧𝗔𝗧𝗦</a></span>
</td>

<td align="center"><span style="font-size:1.3em;">│</span></td>

<td align="center" width="12%">
<span style="font-size:1.55em;">✅</span><br>
<span style="font-size:1.4em;"><a href="https://github.com/Dreamerol/RESUME">𝗥𝗘𝗦𝗨𝗠𝗘</a></span>
</td>


<td align="center"><span style="font-size:1.3em;">│</span></td>


<td align="center" width="12%">
<span style="font-size:1.55em;">🔗</span><br>
<span style="font-size:1.4em;"><a href="https://www.linkedin.com/in/mihaela-koseva-software-engineer">𝗟𝗜𝗡𝗞𝗘𝗗𝗜𝗡</a></span>
</td>

<td align="center"><span style="font-size:1.3em;">│</span></td>



<td align="center" width="12%">
<span style="font-size:1.55em;">✉️</span><br>
<span style="font-size:1.4em;"><a href="https://raw.githubusercontent.com/Dreamerol/Dreamerol/main/MIHAELA_KOSEVA_VIZITKA.jpg">𝗖𝗢𝗡𝗧𝗔𝗖𝗧</a></span>
</td>





</tr>
</table>

</div>








---




<br>

<br>




# 📹 Multi-Camera Computer Vision System

### Deep Learning-Based Depth Estimation, 3D Reconstruction & Proximity Detection

[![Check that the program runs](https://github.com/Dreamerol/MULTI-CAMERA-SYSTEM/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/Dreamerol/MULTI-CAMERA-SYSTEM/actions/workflows/check.yml)

## 📌 Project Overview

A multi-camera computer vision system that integrates deep learning and classical computer vision techniques to remove fog from the frames, estimate scene depth, track visual features, reconstruct 3D spatial coordinates, and identify potentially hazardous objects within a predefined proximity range.

The system processes multiple video streams concurrently using Python's multithreading capabilities. A convolutional neural network (CNN) predicts pixel-wise depth maps, while camera calibration parameters and optical flow techniques support feature tracking and 3D point reconstruction.

Reconstructed spatial coordinates are used to calculate distances from individual cameras. When a point is detected within the configured **1-meter safety threshold**, the system generates a proximity event and communicates it across camera-processing threads through shared synchronization and event mechanisms.

The project combines neural network architectures, geometric computer vision, optical flow, camera calibration, and concurrent video processing into a unified processing pipeline.

---

## ✨ Key Features

- 🎥 **Multi-Camera Processing** – Concurrent processing of multiple video streams.
- 🌫️ **Defogging** – Haze removal with the dark channel prior and a guided filter.
- 🧠 **Deep Learning-Based Depth Estimation** – CNN-based prediction of dense depth maps.
- 🏗️ **U-Net Architecture** – Encoder-decoder network with convolutional layers and skip connections.
- 🔬 **Experimental ConvLSTM Architecture** – Exploration of temporal feature modeling.
- 🎯 **Feature Detection and Tracking** – Detection and tracking of visual feature points.
- 🌊 **Optical Flow** – Sparse Lucas-Kanade tracking in the main pipeline; dense Farneback flow in the separate class `OptFlow`.
- 📐 **3D Reconstruction** – Conversion of image coordinates into 3D spatial coordinates using camera intrinsics and estimated depth.
- 📏 **Euclidean Distance Estimation** – Calculation of spatial distances from camera reference points.
- 🚨 **Proximity Detection** – Detection events triggered by a 1-meter threshold.
- ⚡ **Concurrent Execution** – Parallel video processing using Python threading and `ThreadPoolExecutor`.
- 📡 **Inter-Thread Communication** – Shared queues, synchronization barriers, and event signaling.

---

## 🛠️ Technology Stack

| Technology         | Application                                          |
| ------------------ | ---------------------------------------------------- |
| Python             | Core implementation                                  |
| PyTorch            | Neural network development and training              |
| OpenCV             | Image processing, feature tracking, and optical flow |
| NumPy              | Numerical and geometric computations                 |
| h5py               | Dataset loading and HDF5/MATLAB file access          |
| ThreadPoolExecutor | Concurrent camera processing                         |
| threading          | Thread synchronization and coordination              |
| queue.Queue        | Inter-thread event communication                     |

---

## 🏗️ System Architecture

The system follows a multi-stage computer vision pipeline, integrating independent camera streams into a shared detection and event-management mechanism.

```text
                    VIDEO INPUT
                         |
             +-----------+-----------+
             |                       |
          CAMERA 1                CAMERA 2
             |                       |
             v                       v
       FRAME CAPTURE           FRAME CAPTURE
             |                       |
             v                       v
       IMAGE PROCESSING        IMAGE PROCESSING
             |                       |
             +-----------+-----------+
                         |
                         v
                  DEPTH ESTIMATION
                         |
                         v
                  FEATURE TRACKING
                         |
                         v
                   OPTICAL FLOW
                         |
                         v
                  3D RECONSTRUCTION
                         |
                         v
                 DISTANCE ESTIMATION
                         |
                         v
                 PROXIMITY EVALUATION
                         |
                  Distance < 1m?
                    /       \
                  YES        NO
                   |          |
                   v          v
              DETECTION    CONTINUE
                EVENT
                   |
                   v
             SHARED QUEUE
                   |
                   v
            SHARED STOP EVENT
                   |
                   v
          CAMERA THREAD COORDINATION
```

### Processing Pipeline

1. **Video Acquisition:** One video file per camera provides the image frames.
2. **Defogging and Depth Estimation:** Each frame is cleaned from fog and a trained CNN predicts its depth map.
3. **Feature Tracking:** Visual feature points are detected and tracked between consecutive frames.
4. **Motion Estimation:** Optical flow algorithms estimate feature displacement.
5. **3D Reconstruction:** Tracked image coordinates and depth estimates are transformed into camera-relative 3D coordinates.
6. **Distance Calculation:** Euclidean distances are calculated for reconstructed points.
7. **Proximity Evaluation:** Spatial points are evaluated against the configured safety threshold.
8. **Event Communication:** Detection events are propagated through shared thread-coordination mechanisms.

---

## 🧠 Deep Learning Architecture

The project explores convolutional neural network architectures for dense depth-map prediction.

### U-Net Encoder-Decoder Architecture

The primary depth estimation architecture follows the U-Net design, consisting of three principal components:

**Encoder**

- Extracts hierarchical spatial features from RGB images.
- Uses convolutional layers and ReLU activations.
- Applies max pooling to progressively reduce spatial resolution.

**Bottleneck**

- Processes high-level feature representations.
- Captures deeper contextual information.

**Decoder**

- Reconstructs spatial resolution through transposed convolutions.
- Combines encoder features through skip connections.
- Produces a single-channel depth prediction map.

Skip connections preserve spatial information and help recover fine-grained image details during reconstruction.

### Model Implementation

The main `DepthNet` implementation:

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

        out2 = self.encoder2(self.pool1(out1))
        out3 = self.bottle(self.pool2(out2))

        out = torch.cat([self.up1(out3), out2], dim=1)
        out = self.dec1(out)

        out = torch.cat([self.up2(out), out1], dim=1)
        out = self.dec2(out)

        return self.final(out)
```

### Additional Architectures

The repository also contains additional experimental network implementations:

- `DepthNet1` – Basic encoder-decoder depth estimation network, not trained.
- `DepthNet2` – Lightweight convolutional architecture, not trained.
- `ConvLSTMCell` – Experimental recurrent convolutional module for temporal feature processing, not part of the pipeline.

### Saved Models

| File                | Content                                                                |
| ------------------- | ---------------------------------------------------------------------- |
| `trained_model.pt`  | Trained `DepthNet`, used by `main.py`                                  |
| `best_depthnet.pth` | Trained weights of another variant; its class is not in the repository |
| `small_model.pt`    | `DepthNet2` with its starting weights, not trained and not used        |

---

## 📂 Dataset

The project uses the **NYU Depth V2** dataset for depth estimation model development and training.

The dataset contains RGB images paired with corresponding ground-truth depth maps and is accessed through MATLAB/HDF5-compatible data storage using `h5py`.

### Dataset Loading

```python
with h5py.File(file_path, "r") as f:
    # h5py reads the MATLAB dimensions in reverse order: [N, C, W, H]
    images = torch.from_numpy(f['images'][:]).float()
    depths = torch.from_numpy(f['depths'][:]).float()

depths = depths.unsqueeze(1)

if images.max() > 1:
    images = images / 255.0
```

### Dataset Components

| Component | Description             |
| --------- | ----------------------- |
| `images`  | RGB input images        |
| `depths`  | Ground-truth depth maps |

---

## 🏋️ Model Training

The depth estimation network is trained using supervised learning with ground-truth depth maps.

### Training Configuration

| Parameter       | Configuration            |
| --------------- | ------------------------ |
| Loss Function   | Mean Squared Error (MSE) |
| Optimizer       | Adam                     |
| Learning Rate   | `0.0001`                 |
| Training Epochs | `50`                     |
| Framework       | PyTorch                  |

### Training Implementation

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

    print(
        f"Epoch {epoch + 1}: "
        f"{total_loss / len(images):.3f}"
    )
```

To train a new model:

```bash
python models.py nyu_depth_v2_labeled.mat new_model.pt
```

### Model Serialization

The whole trained model is saved using PyTorch:

```python
torch.save(model, model_path)
```

---

## 🎯 Feature Detection and Optical Flow

The system implements feature-based motion estimation using OpenCV.

Feature points are detected in consecutive frames and tracked to estimate their displacement across the image plane.

### Good Features to Track

The Shi-Tomasi corner detection algorithm identifies suitable visual features:

```python
prevPts = cv2.goodFeaturesToTrack(
    prev,
    maxCorners=25,
    qualityLevel=0.1,
    minDistance=10
)
```

### Lucas-Kanade Optical Flow

Sparse optical flow tracks individual feature points between consecutive frames.

```python
nextPts, status, err = cv2.calcOpticalFlowPyrLK(
    prev,
    new,
    prevPts,
    None
)

nextPts = nextPts[status.flatten() == 1]
```

The algorithm estimates the displacement of selected feature points, supporting temporal feature tracking and subsequent geometric reconstruction.

### Farneback Dense Optical Flow

Dense optical flow estimates motion vectors for pixels across the image.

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

Both sparse and dense optical flow implementations provide complementary approaches to image motion estimation.

---

## 📐 3D Reconstruction and Camera Geometry

The system transforms 2D image coordinates into camera-relative 3D coordinates using depth estimates and intrinsic camera calibration parameters.

Given a pixel coordinate ((x,y)), depth (Z), and camera intrinsic parameters, the corresponding 3D point is reconstructed as:

[
X = \frac{(x-c_x)Z}{f_x}
]

[
Y = \frac{(y-c_y)Z}{f_y}
]

[
Z = \text{DepthMap}(y,x)
]

Where:

- (f_x, f_y) – Camera focal lengths.
- (c_x, c_y) – Principal point coordinates.
- (Z) – Estimated depth.
- (X,Y,Z) – Reconstructed camera-relative spatial coordinates.

### Euclidean Distance Calculation

The spatial distance of each reconstructed point from the camera coordinate origin is calculated using the Euclidean norm:

```python
distance = np.linalg.norm(
    np.array(threeD_points),
    axis=1
)
```

The reconstructed points are then evaluated and sorted according to their spatial distance.

Points outside the image and points without a positive depth are skipped.

**Important:** The model was trained on indoor images with depth in meters. Its accuracy has not been measured on other cameras, so the 1-meter threshold is an estimate and not a safety guarantee.

---

## 🚨 Proximity Detection and Event Management

The proximity detection mechanism evaluates reconstructed 3D points against a predefined distance threshold.

The current implementation uses a **1-meter threshold**.

### Detection Logic

```python
if np.any(Edist < THRESHOLD):
    self.eventQueue.put(
        f"A close object to camera-{self.id} - {Edist[0]:.2f} m"
    )

    self.stop_event.set()
```

When a point falls within the configured proximity range:

1. A proximity detection event is generated.
2. The event is published to a shared `queue.Queue`.
3. A shared `threading.Event` is activated.
4. The other camera threads see the signal at their next frame and stop.
5. The program prints the messages after all the threads have finished.

This architecture enables communication between independently executing camera-processing threads without requiring direct thread-to-thread interaction.

---

## ⚡ Concurrent Multi-Camera Processing

Multiple camera streams are processed concurrently using Python's `ThreadPoolExecutor` and synchronization primitives.

### Thread Execution

```python
gate_barrier = threading.Barrier(N)

with ThreadPoolExecutor(max_workers=N) as executor:
    tasks = [
        executor.submit(d.video_reader, gate_barrier)
        for d in self.defoggers
    ]
```

When a camera finishes, it releases the barrier, so the other cameras continue without waiting for it.

### Concurrency Components

| Component            | Responsibility                                |
| -------------------- | --------------------------------------------- |
| `ThreadPoolExecutor` | Executes camera-processing tasks concurrently |
| `threading.Barrier`  | Synchronizes participating camera threads     |
| `queue.Queue`        | Transfers detection messages between threads  |
| `threading.Event`    | Communicates shared stopping signals          |

Each camera maintains its own calibration parameters while sharing the trained depth estimation model and event-management infrastructure.

---

## 📦 Installation

Clone the repository:

```bash
git clone <repository-url>
cd MULTI-CAMERA-SYSTEM
```

Install the required Python packages:

```bash
pip install numpy opencv-python torch h5py
```

For GPU acceleration, install a PyTorch distribution compatible with your CUDA version and hardware configuration.

---

## ▶️ Running the Project

Get the latest version and give one video file for each camera:

```bash
git switch main
git pull
python main.py video1.mp4 video2.mp4
```

| Option          | Meaning                                                   | Default            |
| --------------- | --------------------------------------------------------- | ------------------ |
| `--model`       | Trained depth estimation model                            | `trained_model.pt` |
| `--calibration` | JSON file with the intrinsic parameters of each camera    | approximate values |
| `--output-dir`  | Folder for the processed videos, one file for each camera | `output`           |

The calibration file holds one entry per camera, in pixels. The numbers below are only an example:

```json
[
  {"cx": 320, "cy": 240, "fx": 520, "fy": 520},
  {"cx": 320, "cy": 240, "fx": 520, "fy": 520}
]
```

> **Configuration Note:** Without a calibration file the program assumes a horizontal field of view of 60 degrees, and the distances are approximate. A GPU is used when it is available.

---

## 📁 Repository Structure

```text
MULTI-CAMERA-SYSTEM/
│
├── main.py              # starts one thread per camera
├── video_reader.py      # frames, depth, tracking, 3D points, alert
├── defogger.py          # fog removal
├── models.py            # networks and training
├── convLSTM.py          # experimental ConvLSTM cell
├── dataRead.py          # shows the content of the dataset file
│
├── tests/smoke_test.py  # runs the program with two generated videos
├── .github/workflows/check.yml
│
├── trained_model.pt
├── best_depthnet.pth
├── small_model.pt
│
└── README.md
```

---

## 🔮 Future Development

Potential areas for further development include:

- Improving depth estimation accuracy and generalization.
- Extending temporal modeling through ConvLSTM architectures.
- Increasing the number of supported camera streams.
- Incorporating multi-camera extrinsic calibration and coordinate alignment.
- Improving 3D reconstruction accuracy and robustness.
- Enhancing feature tracking under challenging visual conditions.
- Adding quantitative depth estimation metrics and evaluation benchmarks.
- Optimizing inference performance and GPU utilization.
- Developing more robust proximity detection and event-management mechanisms.

---

## 🚧 Project Status

**Under Development**

This project represents an ongoing exploration of deep learning, geometric computer vision, 3D scene understanding, and concurrent multi-camera processing.

Additional functionality, performance improvements, and technical documentation will be introduced as development progresses.



---






<br>







<h2 align="center">⭐ Explore repos & star favorites</h2>
<div align="center">
<p style="font-size:7px; line-height:1.2; letter-spacing:0.1px;">
Mihaela Koseva (Михаела Косева) • Sofia University (Софийски Университет) • SMG (СМГ) • Sofia • AI Engineer • Software Engineer • Applied AI • Applied Machine Learning • LLMs (Large Language Models) • RAG (Retrieval-Augmented Generation) • NLP (Natural Language Processing) • Information Retrieval • Vector Embeddings • Semantic Search • Deep Learning • Neural Networks • Model Optimization • Computer Vision • Image Processing • OpenCV • Object Detection • Data Science • Python • C++ • Java • SQL • PyTorch • TensorFlow • Scikit-learn • Pandas • NumPy • ETL • Data Modeling • Data Systems & APIs • MLOps • Git • GitHub: Dreamerol • github.com/Dreamerol
</p>
<p style="font-size:7px; opacity:0.7;">
© 2026 Mihaela Koseva (Михаела Косева) • Sofia University (Софийски Университет) • Original design
</p>
<p style="font-size:7px; opacity:0.7;">
🔗 GitHub:
<a href="https://github.com/Dreamerol" aria-label="Mihaela Koseva (Михаела Косева) • Sofia University (Софийски Университет) • SMG (СМГ) • Sofia • AI Engineer • Applied AI • Applied Machine Learning • Software Engineer • LLMs (Large Language Models) • RAG (Retrieval-Augmented Generation) • NLP (Natural Language Processing) • Information Retrieval • Vector Embeddings • Semantic Search • Deep Learning • Neural Networks • Model Optimization • Computer Vision • Image Processing • OpenCV • Object Detection • Data Science • Python • C++ • Java • SQL • PyTorch • TensorFlow • Scikit-learn • Pandas • NumPy • ETL • Data Modeling • Data Systems & APIs • MLOps • Git • GitHub: Dreamerol • github.com/Dreamerol">Dreamerol • Mihaela Koseva (Михаела Косева) • AI Engineer • Data & Computer Vision</a>
</p>
</div>










<br><br><br>












<div align="center">

<a href="https://github.com/Dreamerol">
  <img 
    src="https://github.com/Dreamerol/Dreamerol/raw/refs/heads/main/MIHAELA%20KOSEVA%20-%20MULTI%20CAMERA-333.jpg"
    width="100%"
    alt="Mihaela Koseva (Михаела Косева), Sofia University (Софийски университет), Software Engineering, AI Engineer, Applied Machine Learning, Data Science, Software Engineer, Backend Engineer, REST APIs, Python, C++, Java, SQL, Mihaela Koseva (Михаела Косева), Sofia University (Софийски университет), Sofia "
  />
</a>

</div>











<br><br><br>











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









