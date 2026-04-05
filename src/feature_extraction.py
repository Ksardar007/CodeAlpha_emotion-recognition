import os
import numpy as np
import librosa

def extract_features(file_path, n_mfcc=40):
    try:
        audio, sr = librosa.load(file_path, res_type='kaiser_fast')
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        return np.mean(mfccs.T, axis=0)
    except Exception as e:
        print(f"Failed to load {file_path}: {e}")
        return None

def load_data(data_path):
    features = []
    labels = []

    emotions = {
        '01': 'neutral',
        '02': 'calm',
        '03': 'happy',
        '04': 'sad',
        '05': 'angry',
        '06': 'fearful',
        '07': 'disgust',
        '08': 'surprised'
    }

    count = 0
    for root, _, files in os.walk(data_path):
        for file in files:
            if file.lower().endswith(".wav"):
                file_path = os.path.join(root, file)
                parts = file.split('-')
                if len(parts) >= 3:
                    label_code = parts[2]
                    label = emotions.get(label_code)
                    if label:
                        feat = extract_features(file_path)
                        if feat is not None:
                            features.append(feat)
                            labels.append(label)
                            count += 1
    print(f"Total WAV files loaded: {count}")
    return np.array(features), np.array(labels)