# 🧠 Real-Time EEG-Based Attention Monitoring System

## 📌 Overview
This project implements a real-time EEG signal processing system to classify cognitive states (Attention vs Relaxation) using machine learning. It integrates hardware (BioAmp EXG + Arduino) with a trained model (based on the DEAP dataset) and provides a live visualization interface.

---

## ⚙️ System Components

### 1. Hardware
- BioAmp EXG Pill (EEG sensor)
- Arduino / STM Board
- Electrodes

### 2. Software
- Python (Signal Processing + ML)
- Arduino IDE
- Libraries:
  - numpy
  - scipy
  - scikit-learn
  - matplotlib
  - pyserial
  - joblib

---

## 📂 Project Structure

```
IDP/
│
├── arduino/
│   └── eeg_arduino.ino        # Arduino code for signal acquisition
│
├── train_eeg.py               # Model training script
├── eeg_model.pkl              # Trained ML model
├── eeg_gui.py                 # Main GUI (real-time system)
├── realtime_eeg.py            # Minimal inference script (optional)
```

---

## 🧠 Methodology

### 1. Dataset
- DEAP Dataset (preprocessed)
- Used only **3 subjects** for efficiency
- Selected channels: **Fp1, Fp2 (frontal region)**
https://www.kaggle.com/datasets/manh123df/deap-dataset?select=deap-dataset
---

### 2. Signal Processing
- Band-pass filtering (0.5–30 Hz)
- Windowing: 1-second (256 samples)

---

### 3. Feature Extraction
From each EEG window:
- Alpha power (8–13 Hz)
- Beta power (13–30 Hz)
- Theta power (4–8 Hz)
- Ratios:
  - Beta / Alpha
  - Theta / Beta

---

### 4. Model
- Algorithm: Random Forest Classifier
- Task: Binary classification (High vs Low Arousal)

---

### 5. Real-Time Pipeline

```
EEG Signal (Arduino)
        ↓
Serial Communication
        ↓
Buffering (256 samples)
        ↓
Feature Extraction
        ↓
ML Model Prediction
        ↓
Smoothing + Thresholding
        ↓
GUI Output (Attention %)
```

---

## 🖥️ Features

- 📈 Live EEG Signal Visualization
- 🎯 Attention / Relaxation Percentage
- 📊 Focus Meter (Progress Bar)
- 🔄 Real-time Prediction
- 🧠 Auto-calibration (adaptive threshold)
- 💾 Recording (CSV)
- ▶️ Playback of recorded sessions

---

## ▶️ How to Run

### Step 1: Upload Arduino Code
- Open `eeg_arduino.ino`
- Upload to board using Arduino IDE
- Ensure baud rate = **115200**

---

### Step 2: Train Model (only once)
```bash
python train_eeg.py
```

---

### Step 3: Run Real-Time System
```bash
python eeg_gui.py
```

---

## ⚠️ Notes

- Ensure correct COM port in Python scripts
- Close Arduino Serial Monitor before running Python
- Hardware signal may be noisy → results are approximate

---

## 🎯 Applications

- Attention monitoring
- Neurofeedback systems
- Brain-computer interfaces (BCI)
- Educational focus tracking

---

## 🚧 Limitations

- Uses only 1–2 EEG channels (vs 32 in DEAP)
- Lower accuracy compared to clinical systems
- Sensitive to noise and electrode placement

---

## 👩‍💻 Authors
- Yashmitha Desai et al.
