# 👓 Smart Glasses for the Visually Impaired

> A wearable, offline-first AI assistive device that tells a visually impaired person **what is in front of them, where it is, and what it says** — using a Raspberry Pi, a camera, and a multi-threaded OpenCV pipeline.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi-red)
![Status](https://img.shields.io/badge/Status-B.Tech%20Final%20Year%20Project-orange)

<p align="center">
  <img src="docs/images/hero_prototype.jpg" alt="Smart glasses prototype" width="600"/>
  <br/><em>Figure 1: Prototype – camera-mounted glasses frame with Raspberry Pi and earphone output</em>
</p>

---

## 📑 Table of Contents
1. [Problem Statement](#1-problem-statement)
2. [Objectives](#2-objectives)
3. [Key Features](#3-key-features)
4. [System Architecture](#4-system-architecture)
5. [Multithreading Design](#5-multithreading-design-the-core-contribution)
6. [Hardware](#6-hardware)
7. [Software Stack](#7-software-stack)
8. [Detection and Speech Logic](#8-detection-and-speech-logic)
9. [Project Structure](#9-project-structure)
10. [Installation and Setup](#10-installation-and-setup)
11. [Usage](#11-usage)
12. [Performance and Benchmarks](#12-performance-and-benchmarks)
13. [Testing](#13-testing)
14. [Limitations](#14-limitations)
15. [Future Scope](#15-future-scope)
16. [Screenshots and Demo](#16-screenshots-and-demo)
17. [Author](#17-author)

---

## 1. Problem Statement

According to the WHO, hundreds of millions of people live with some form of vision impairment. Traditional aids such as the white cane detect only ground-level obstacles within arm's reach, and cannot tell a person *what* an object is, read a sign, or warn about a head-height hazard. Commercial smart-vision devices exist but are expensive and often depend on a cloud connection.

**This project builds a low-cost, wearable, offline-capable assistant** that converts the visual scene into short spoken messages in real time.

## 2. Objectives

| # | Objective |
|---|-----------|
| 1 | Detect common everyday objects in real time on a Raspberry Pi (edge device, no cloud) |
| 2 | Convert detections into natural, non-overwhelming speech using text-to-speech |
| 3 | Keep end-to-end latency low by running capture, inference and speech **concurrently** |
| 4 | Let the user control the device **hands-free by voice** |
| 5 | Keep the total hardware cost low and the device lightweight and wearable |

## 3. Key Features

Status legend: ✅ Implemented · 🛠️ In progress · 🗺️ Planned

> **Note to reviewers:** features are marked honestly. Core features are the ones demonstrated in the project; the rest are documented as the roadmap.

| Feature | Description | Status |
|---------|-------------|--------|
| **Real-time object detection** | Detects everyday objects (person, chair, door, bottle, vehicle, etc.) from the live camera stream using a lightweight DNN model through OpenCV | ✅ |
| **Text-to-Speech feedback** | Speaks detected objects through earphones, with no internet needed | ✅ |
| **Multi-threaded pipeline** | Capture, inference, and speech run as independent threads connected by thread-safe queues | ✅ |
| **Low-latency edge inference** | Frame-dropping queue + reduced input resolution so the user hears *current* information, not stale frames | ✅ |
| **Voice commands** | "Start", "Stop", "Read text", "What is in front of me" using the Speech Recognition library | ✅ |
| **Direction awareness** | Says *where* an object is: left, centre, or right, based on bounding-box position | 🛠️ |
| **Approximate distance estimation** | Estimates "near / medium / far" from bounding-box size (optionally an ultrasonic sensor) | 🛠️ |
| **Smart speech scheduling** | Priority queue (danger > person > object), duplicate suppression, and a cooldown so the same object is not repeated endlessly | 🛠️ |
| **Text reading (OCR)** | Reads signs, labels, and documents on demand with Tesseract | 🗺️ |
| **Obstacle proximity alert** | Beeps faster as an obstacle gets closer (ultrasonic HC-SR04) | 🗺️ |
| **Low-battery announcement** | Spoken warning when the power bank is low | 🗺️ |
| **Multi-language speech** | Hindi / Kannada voice output | 🗺️ |

## 4. System Architecture

```mermaid
flowchart LR
    CAM[📷 Camera Module] --> T1[Thread 1<br/>Frame Capture]
    T1 -->|latest frame only| Q1[(Frame Queue<br/>maxsize=1)]
    Q1 --> T2[Thread 2<br/>Object Detection<br/>OpenCV DNN]
    T2 -->|detections + direction + distance| Q2[(Priority Speech Queue)]
    MIC[🎤 Microphone] --> T4[Thread 4<br/>Voice Command Listener]
    T4 -->|commands| CTRL{{Controller / State}}
    CTRL --> T2
    CTRL --> T3
    Q2 --> T3[Thread 3<br/>TTS Engine]
    T3 --> EAR[🎧 Earphones]
```

<p align="center">
  <img src="docs/images/architecture_diagram.png" alt="System architecture" width="700"/>
  <br/><em>Figure 2: High-level system architecture</em>
</p>

### Data flow in one sentence
Camera → capture thread → *latest-frame* queue → detection thread → priority speech queue → TTS thread → earphones, while a separate voice-listener thread can change the device's mode at any time.

## 5. Multithreading Design (the core contribution)

A single-threaded loop (`capture → detect → speak → repeat`) **blocks** while the speech engine is talking, so the camera feed freezes and the user hears outdated information. Splitting the work into threads removes that bottleneck.

| Thread | Responsibility | Why it is separate |
|--------|----------------|--------------------|
| **T1 – Capture** | Reads frames continuously, keeps only the newest | Camera I/O is slow; must never wait for the model |
| **T2 – Inference** | Runs the DNN on the newest frame, builds detection messages | CPU-heavy; its speed sets the effective FPS |
| **T3 – Speech (TTS)** | Speaks messages from the priority queue | Speech takes seconds; must not block vision |
| **T4 – Voice commands** | Listens for spoken commands | Microphone listening is blocking |

### Design decisions worth defending

1. **`queue.Queue(maxsize=1)` with drop-oldest policy.** If inference is slower than the camera, old frames are discarded. Low latency is more important than processing every frame for a navigation aid.
2. **Why threads and not processes?** The workload is dominated by I/O waits (camera, audio) and by OpenCV/NumPy calls that release the GIL, so threads give real concurrency with far less memory than multiprocessing on a Raspberry Pi.
3. **Thread-safe communication** through `queue.Queue` and `threading.Event` rather than shared globals, to avoid race conditions.
4. **Graceful shutdown** using a shared `stop_event` so all threads exit cleanly.

### Simplified code sketch

```python
import threading, queue, time, cv2

frame_q  = queue.Queue(maxsize=1)      # only the freshest frame
speech_q = queue.PriorityQueue()       # (priority, timestamp, text)
stop_event = threading.Event()

def capture_loop(cap):
    while not stop_event.is_set():
        ok, frame = cap.read()
        if not ok:
            continue
        if frame_q.full():
            try: frame_q.get_nowait()  # drop the stale frame
            except queue.Empty: pass
        frame_q.put(frame)

def inference_loop(net, labels):
    while not stop_event.is_set():
        try:
            frame = frame_q.get(timeout=0.5)
        except queue.Empty:
            continue
        for label, conf, box in detect(net, frame):
            speech_q.put((priority_of(label), time.time(), describe(label, box, frame.shape)))

def speech_loop(engine):
    while not stop_event.is_set():
        try:
            _, _, text = speech_q.get(timeout=0.5)
        except queue.Empty:
            continue
        engine.say(text)
        engine.runAndWait()

threads = [
    threading.Thread(target=capture_loop,   args=(cap,),          daemon=True),
    threading.Thread(target=inference_loop, args=(net, labels),   daemon=True),
    threading.Thread(target=speech_loop,    args=(tts_engine,),   daemon=True),
]
for t in threads: t.start()
```

## 6. Hardware

| Component | Purpose | Notes |
|-----------|---------|-------|
| Raspberry Pi 4 (4 GB) | Main compute unit | Pi 3B+ also works at lower FPS |
| Pi Camera Module / USB camera | Scene capture | Mounted on the glasses frame |
| USB microphone | Voice commands | Small lapel / clip-on type |
| Earphones / bone-conduction headset | Audio output | Bone conduction keeps ears open for ambient sound |
| Power bank (5V, 3A) | Portable power | Worn at the waist or in a pocket |
| *(Optional)* HC-SR04 ultrasonic sensor | Short-range obstacle distance | Planned |
| Glasses frame + 3D-printed / custom mount | Wearable housing | |

<p align="center">
  <img src="docs/images/hardware_connections.png" alt="Hardware connections" width="600"/>
  <br/><em>Figure 3: Hardware connection diagram</em>
</p>

## 7. Software Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3 |
| Computer vision | OpenCV (`cv2.dnn`) |
| Detection model | Lightweight pre-trained model (e.g., MobileNet-SSD on COCO classes) |
| Speech output | `pyttsx3` / `espeak` (offline TTS) |
| Voice input | `SpeechRecognition` (+ PyAudio) |
| Concurrency | `threading`, `queue`, `Event` |
| OCR (planned) | Tesseract via `pytesseract` |
| OS | Raspberry Pi OS |

## 8. Detection and Speech Logic

### 8.1 Detection
1. Resize the frame (e.g., 300×300) for the network
2. Run a forward pass, filter by a **confidence threshold** (e.g., 0.5)
3. Apply **Non-Maximum Suppression** to remove duplicate boxes
4. Keep only classes useful to the user (people, vehicles, furniture, doors, stairs, etc.)

### 8.2 Direction (left / centre / right)
The frame is divided into three vertical zones; the horizontal centre of each bounding box decides the zone.

```
|   LEFT (0–33%)   |  CENTRE (33–66%)  |  RIGHT (66–100%)  |
```

### 8.3 Approximate distance
Bounding-box area as a fraction of the frame is mapped to **near / medium / far**. This is a heuristic and not a measured distance (see [Limitations](#14-limitations)). An ultrasonic sensor is the planned upgrade for accurate short-range distance.

### 8.4 Speech scheduling

| Priority | Examples | Behaviour |
|----------|----------|-----------|
| 1 (highest) | Vehicle, stairs, very near obstacle | Interrupts lower priorities |
| 2 | Person | Spoken normally |
| 3 | Everyday objects | Spoken only if not repeated within the cooldown |

- **Cooldown:** the same label is not repeated for N seconds
- **Summarisation:** "Person on your left, chair ahead" instead of 5 separate sentences

### 8.5 Voice commands

| Command | Action |
|---------|--------|
| "Start" / "Stop" | Enable / pause detection announcements |
| "What is in front of me" | One-time scene description |
| "Read text" | Capture and read text (OCR – planned) |
| "Volume up / down" | Adjust speech volume |

## 9. Project Structure

```
smart-glasses/
├── README.md
├── requirements.txt
├── LICENSE
├── main.py                    # entry point, starts all threads
├── config.py                  # thresholds, cooldowns, model paths
├── core/
│   ├── capture.py             # Thread 1 – camera
│   ├── detector.py            # Thread 2 – OpenCV DNN inference
│   ├── speech.py              # Thread 3 – TTS + priority queue
│   ├── voice_commands.py      # Thread 4 – speech recognition
│   └── utils.py               # direction, distance, NMS helpers
├── models/
│   ├── MobileNetSSD_deploy.prototxt
│   ├── MobileNetSSD_deploy.caffemodel
│   └── labels.txt
├── tests/
│   ├── test_direction.py
│   ├── test_distance.py
│   └── test_speech_queue.py
├── docs/
│   ├── images/                # screenshots, diagrams, photos
│   ├── report.pdf             # project report
│   └── demo.mp4
└── scripts/
    └── setup_pi.sh            # installs dependencies on Raspberry Pi
```

## 10. Installation and Setup

```bash
# 1. Clone
git clone https://github.com/<your-username>/smart-glasses.git
cd smart-glasses

# 2. System dependencies (Raspberry Pi OS)
sudo apt update
sudo apt install -y python3-pip python3-opencv espeak portaudio19-dev flac

# 3. Python dependencies
pip3 install -r requirements.txt

# 4. Run
python3 main.py
```

**`requirements.txt`**
```
opencv-python
numpy
pyttsx3
SpeechRecognition
PyAudio
pytesseract   # optional, for text reading
```

## 11. Usage

1. Wear the glasses and connect the power bank
2. Run `python3 main.py` (or enable auto-start on boot with `systemd`)
3. Wait for the spoken message **"System ready"**
4. Walk normally; the device announces objects around you
5. Use voice commands to control it

## 12. Performance and Benchmarks

> Fill this table with **your own measured values** before publishing. Measured numbers are far more credible than estimates.

| Metric | Single-threaded | Multi-threaded (this project) |
|--------|-----------------|-------------------------------|
| Average FPS | _measure_ | _measure_ |
| Detection-to-speech latency (ms) | _measure_ | _measure_ |
| CPU usage (%) | _measure_ | _measure_ |
| Battery life (hours) | _measure_ | _measure_ |

**How to measure:** log `time.time()` at frame capture and again when TTS starts; the difference is the end-to-end latency. Run both versions for 5 minutes and average.

## 13. Testing

- **Unit tests** for direction, distance, and priority-queue logic
- **Functional tests**: indoor (room, corridor), outdoor (road, campus)
- **Lighting tests**: bright, normal, dim
- **Accuracy**: manual check of correct / missed / false detections over a sample set
- **User trial** (if possible): feedback from volunteers using blindfolds

## 14. Limitations

- Pre-trained models only recognise a fixed set of object classes
- Distance from bounding-box size is approximate
- Accuracy drops in low light and with motion blur
- Raspberry Pi CPU limits frame rate and model size
- Speech recognition accuracy depends on microphone quality and ambient noise
- Not a replacement for a white cane or guide dog; it is an *assistive supplement*

## 15. Future Scope

- Hardware acceleration (Coral USB TPU / Pi AI Kit) for higher FPS
- Custom-trained model for Indian road scenes (autorickshaws, potholes, speed breakers)
- GPS + navigation instructions
- Face recognition for known people
- Currency recognition
- Haptic feedback (vibration) for silent alerts
- Mobile companion app and emergency SOS to a caregiver
- Multi-language support

## 16. Screenshots and Demo

| | |
|---|---|
| ![Detection output](docs/images/detection_output.png) | ![Terminal log](docs/images/terminal_log.png) |
| *Detection with bounding boxes* | *Speech log with timestamps* |

🎥 **Demo video:** [Watch here](docs/demo.mp4)

## 17. Author

**Mayank**
B.Tech (Computer Science, IoT specialization)
🔗 GitHub: `https://github.com/<your-username>` · LinkedIn: `https://linkedin.com/in/<your-profile>`

---

⭐ If you find this project useful, consider starring the repo.
