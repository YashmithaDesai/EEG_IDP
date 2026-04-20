import serial
import numpy as np
from scipy.signal import welch
import joblib

# CONFIG
PORT = 'COM5'
BAUD = 115200
FS = 256
WINDOW_SIZE = 256

# LOAD MODEL
model = joblib.load("eeg_model.pkl")

# BANDPOWER
def bandpower(signal, band):
    f, Pxx = welch(signal, FS, nperseg=128)
    idx = (f >= band[0]) & (f <= band[1])
    return np.trapz(Pxx[idx], f[idx])

# FEATURE EXTRACTION
def extract_features(signal):
    alpha = bandpower(signal, [8,13])
    beta  = bandpower(signal, [13,30])
    theta = bandpower(signal, [4,8])

    beta_alpha = beta/alpha if alpha != 0 else 0
    theta_beta = theta/beta if beta != 0 else 0

    return [alpha, beta, theta, beta_alpha, theta_beta] * 2

# SERIAL
ser = serial.Serial(PORT, BAUD, timeout=1)
buffer = []

print("Running real-time EEG (no GUI)...")

while True:
    try:
        val = float(ser.readline().decode().strip())
        buffer.append(val)
    except:
        continue

    if len(buffer) >= WINDOW_SIZE:
        window = buffer[:WINDOW_SIZE]
        del buffer[:WINDOW_SIZE]

        signal = np.array(window)
        features = np.array(extract_features(signal)).reshape(1,-1)

        prob = model.predict_proba(features)[0][1]

        if prob > 0.6:
            print(f"HIGH ATTENTION ({prob:.2f})")
        else:
            print(f"RELAXED ({prob:.2f})")