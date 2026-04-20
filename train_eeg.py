import os
import pickle
import numpy as np
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib

# -----------------------------
# CONFIG
# -----------------------------
DATA_PATH = "data_preprocessed_python"
FILES = ["s01.dat", "s02.dat", "s03.dat"]  # you can add more
CHANNELS = [0, 1]  # Fp1, Fp2
FS = 128  # sampling rate (DEAP)

# -----------------------------
# BANDPOWER FUNCTION
# -----------------------------
def bandpower(signal, band):
    f, Pxx = welch(signal, FS, nperseg=256)
    idx = (f >= band[0]) & (f <= band[1])
    return np.trapz(Pxx[idx], f[idx])

# -----------------------------
# FEATURE EXTRACTION
# -----------------------------
def extract_features(trial):
    feats = []
    
    for ch in trial:
        alpha = bandpower(ch, [8, 13])
        beta  = bandpower(ch, [13, 30])
        theta = bandpower(ch, [4, 8])

        # avoid division by zero
        beta_alpha = beta / alpha if alpha != 0 else 0
        theta_beta = theta / beta if beta != 0 else 0

        feats.extend([alpha, beta, theta, beta_alpha, theta_beta])
    
    return feats

# -----------------------------
# LOAD + PROCESS DATA
# -----------------------------
all_features = []
all_labels = []

for file in FILES:
    path = os.path.join(DATA_PATH, file)
    
    with open(path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')
    
    X = data['data'][:, CHANNELS, :]   # select channels
    y = data['labels'][:, 1]           # arousal
    
    # convert to binary labels
    labels = (y > 5).astype(int)

    # remove baseline (first 3 seconds)
    X = X[:, :, 384:]

    # process each trial
    for trial, label in zip(X, labels):
        feats = extract_features(trial)
        all_features.append(feats)
        all_labels.append(label)

# convert to numpy
X_final = np.array(all_features)
y_final = np.array(all_labels)

print("Dataset shape:", X_final.shape)

# -----------------------------
# TRAIN MODEL
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_final, y_final, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print("Model Accuracy:", accuracy)

# -----------------------------
# SAVE MODEL
# -----------------------------
joblib.dump(model, "eeg_model.pkl")
print("Model saved as eeg_model.pkl")