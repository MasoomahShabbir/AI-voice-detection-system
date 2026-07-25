import os
import numpy as np
import librosa
import cv2
import joblib
import tensorflow as tf
from keras import layers, models

# Folders Configuration
HUMAN_DIR = "data/human/"
AI_DIR = "data/ai/"

def extract_features_and_spectrogram(file_path):
    # Load Audio (Librosa converts .ogg, .wav, and .mp3 automatically)
    y, sr = librosa.load(file_path, sr=22050)
    y = librosa.util.normalize(y)
    
    # 1. Feature Extraction for Random Forest
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    jitter = np.var(centroid) / 1000000
    harmonic, percussive = librosa.effects.hpss(y)
    hnr = np.mean(np.abs(harmonic)) / (np.mean(np.abs(percussive)) + 1e-9)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_var = np.var(mfccs)
    rf_features = [jitter, hnr, mfcc_var]
    
    # 2. Spectrogram Processing for CNN
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    img = cv2.resize(S_dB, (128, 128))
    img = (img - img.min()) / (img.max() - img.min() + 1e-9)
    
    return rf_features, img

def load_dataset():
    X_rf, X_cnn, y_labels = [], [], []
    
    # Process Human Voices (Label = 1)
    if os.path.exists(HUMAN_DIR):
        print("Processing Human Voices...")
        for file in os.listdir(HUMAN_DIR):
            # FIX: Added .ogg extension support explicitly
            if file.lower().endswith(('.wav', '.mp3', '.ogg')):
                try:
                    rf_f, cnn_f = extract_features_and_spectrogram(os.path.join(HUMAN_DIR, file))
                    X_rf.append(rf_f)
                    X_cnn.append(cnn_f)
                    y_labels.append(1) # Human = 1
                    print(f"✅ Successfully loaded human file: {file}")
                except Exception as e:
                    print(f"❌ Error loading {file}: {e}")

    # Process AI Voices (Label = 0)
    if os.path.exists(AI_DIR):
        print("Processing AI Voices...")
        for file in os.listdir(AI_DIR):
            if file.lower().endswith(('.wav', '.mp3', '.ogg')):
                try:
                    rf_f, cnn_f = extract_features_and_spectrogram(os.path.join(AI_DIR, file))
                    X_rf.append(rf_f)
                    X_cnn.append(cnn_f)
                    y_labels.append(0) # AI = 0
                    print(f"✅ Successfully loaded AI file: {file}")
                except Exception as e:
                    print(f"❌ Error loading {file}: {e}")
                    
    return np.array(X_rf), np.array(X_cnn).reshape(-1, 128, 128, 1), np.array(y_labels)

# --- Main Training Flow ---
if __name__ == "__main__":
    X_rf, X_cnn, y = load_dataset()
    
    if len(y) == 0:
        print("⚠️ Data folders khali hain! Check karein ke files sahi formats (.ogg, .wav) mein hain.")
    else:
        print(f"\n📊 Dataset Loaded: Total {len(y)} samples mile.")
        
        # 1. Train Random Forest
        from sklearn.ensemble import RandomForestClassifier
        print("\n🌲 Training Random Forest Classifier...")
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(X_rf, y)
        joblib.dump(rf_model, 'voice_model.pkl')
        print("✅ Random Forest model saved as 'voice_model.pkl'")
        
        # 2. Train CNN
        print("\n🚀 Training CNN Deep Learning Model...")
        cnn = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 1)),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dense(1, activation='sigmoid')
        ])
        cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        
        # Epochs barha diye hain taake tiny dataset par model achi tarah seekh sake
        cnn.fit(X_cnn, y, epochs=25, batch_size=4, verbose=1)
        cnn.save('voice_cnn.h5')
        print("✅ CNN model saved as 'voice_cnn.h5'")
        print("\n🎉 All models trained successfully! Ab aap GUI run kar sakte hain.")