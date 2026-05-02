import serial
import numpy as np
from scipy.signal import welch
import joblib
import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from collections import deque
import threading
import time
import csv

# ---------------- CONFIG ----------------
PORT = 'COM5'
BAUD = 115200
FS = 256
WINDOW_SIZE = 256

SMOOTHING_WINDOW = 5

# ---------------- LOAD MODEL ----------------
model = joblib.load("eeg_model.pkl")

# ---------------- BANDPOWER ----------------
def bandpower(signal, band):
    f, Pxx = welch(signal, FS, nperseg=128)
    idx = (f >= band[0]) & (f <= band[1])
    return np.trapezoid(Pxx[idx], f[idx])

def extract_features(signal):
    alpha = bandpower(signal, [8,13])
    beta  = bandpower(signal, [13,30])
    theta = bandpower(signal, [4,8])

    beta_alpha = beta/alpha if alpha != 0 else 0
    theta_beta = theta/beta if beta != 0 else 0

    return [alpha, beta, theta, beta_alpha, theta_beta] * 2

# ---------------- GLOBALS ----------------
buffer = []
signal_history = deque(maxlen=1024)
conf_history = deque(maxlen=SMOOTHING_WINDOW)

recording = []
is_recording = False
is_playback = False

threshold = 0.5
calibrated = False

# Calibration storage
calibration_values = []

# ---------------- SERIAL THREAD ----------------
def read_serial():
    global buffer
    ser = serial.Serial(PORT, BAUD, timeout=1)
    
    while True:
        try:
            line = ser.readline().decode().strip()
            val = float(line)
            buffer.append(val)
            signal_history.append(val)
        except:
            continue

# ---------------- PROCESS LOOP ----------------
def process():
    global calibrated, threshold

    if len(buffer) >= WINDOW_SIZE:
        window = buffer[:WINDOW_SIZE]
        del buffer[:WINDOW_SIZE]

        signal = np.array(window)
        features = np.array(extract_features(signal)).reshape(1,-1)

        prob = model.predict_proba(features)[0][1]
        conf_history.append(prob)

        smooth_conf = np.mean(conf_history)

        # -------- Calibration Phase --------
        if not calibrated:
            calibration_values.append(smooth_conf)
            status_var.set("Calibrating...")

            if len(calibration_values) > 20:
                threshold = np.mean(calibration_values)
                calibrated = True
                status_var.set("Calibration Done")

        # -------- Prediction --------
        attention = int(smooth_conf * 100)
        relaxation = 100 - attention

        attention_var.set(f"Attention: {attention}%")
        relax_var.set(f"Relaxation: {relaxation}%")

        progress['value'] = attention

        if is_recording:
            recording.append(smooth_conf)

    root.after(100, process)

# ---------------- RECORDING ----------------
def start_record():
    global is_recording, recording
    recording = []
    is_recording = True
    status_var.set("Recording...")

def stop_record():
    global is_recording
    is_recording = False
    status_var.set("Recording Stopped")

    with open("recording.csv", "w", newline="") as f:
        writer = csv.writer(f)
        for val in recording:
            writer.writerow([val])

# ---------------- PLAYBACK ----------------
def playback():
    global is_playback
    is_playback = True
    status_var.set("Playback")

    try:
        with open("recording.csv") as f:
            data = [float(row[0]) for row in csv.reader(f)]

        for val in data:
            if not is_playback:
                break
            progress['value'] = val * 100
            time.sleep(0.1)

    except:
        status_var.set("No recording found")

def stop_playback():
    global is_playback
    is_playback = False
    status_var.set("Playback Stopped")

# ---------------- GUI ----------------
root = tk.Tk()
root.title("EEG Attention Monitor")

# Labels
attention_var = tk.StringVar(value="Attention: 0%")
relax_var = tk.StringVar(value="Relaxation: 0%")
status_var = tk.StringVar(value="Starting...")

tk.Label(root, textvariable=attention_var, font=("Arial", 16)).pack()
tk.Label(root, textvariable=relax_var, font=("Arial", 16)).pack()
tk.Label(root, textvariable=status_var, font=("Arial", 12)).pack()

# Progress Bar (Focus Meter)
progress = ttk.Progressbar(root, length=300, mode='determinate')
progress.pack(pady=10)

# Buttons
tk.Button(root, text="Start Recording", command=start_record).pack()
tk.Button(root, text="Stop Recording", command=stop_record).pack()
tk.Button(root, text="Playback", command=lambda: threading.Thread(target=playback).start()).pack()
tk.Button(root, text="Stop Playback", command=stop_playback).pack()

# Plot
fig, ax = plt.subplots(figsize=(5,3))
line, = ax.plot([], [])
ax.set_ylim(-2,2)

canvas = FigureCanvasTkAgg(fig, master=root)
canvas.get_tk_widget().pack()

def update_plot():
    if signal_history:
        line.set_data(range(len(signal_history)), list(signal_history))
        ax.set_xlim(0, len(signal_history))
        canvas.draw()
    root.after(100, update_plot)

# Start threads
threading.Thread(target=read_serial, daemon=True).start()

# Start loops
update_plot()
process()

root.mainloop()