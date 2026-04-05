# src/train_model.py
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from feature_extraction import load_data

# Absolute paths to match your setup
DATA_PATH = r"C:\Users\kunal\Desktop\Emotion-Recognition\data\RAVDESS"
MODELS_PATH = r"C:\Users\kunal\Desktop\Emotion-Recognition\models"

# Create models folder safely
if os.path.exists(MODELS_PATH):
    if os.path.isfile(MODELS_PATH):
        os.remove(MODELS_PATH)
        os.makedirs(MODELS_PATH)
else:
    os.makedirs(MODELS_PATH)

# Load dataset
X, y = load_data(DATA_PATH)

if X.size == 0 or y.size == 0:
    print("ERROR: No data to train the model. Exiting.")
    exit()

print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features.")

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train Random Forest
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X, y_encoded)

# Save model and label encoder
joblib.dump(clf, os.path.join(MODELS_PATH, "emotion_model.pkl"))
joblib.dump(le, os.path.join(MODELS_PATH, "label_encoder.pkl"))

print("Model and label encoder saved successfully!")