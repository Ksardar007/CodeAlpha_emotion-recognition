# src/evaluate_model.py
import os
import joblib
from sklearn.metrics import classification_report, confusion_matrix
from feature_extraction import load_data

DATA_PATH = r"C:\Users\kunal\Desktop\Emotion-Recognition\data\RAVDESS"
MODELS_PATH = r"C:\Users\kunal\Desktop\Emotion-Recognition\models"

# Load trained model
clf = joblib.load(os.path.join(MODELS_PATH, "emotion_model.pkl"))
le = joblib.load(os.path.join(MODELS_PATH, "label_encoder.pkl"))

# Load dataset again (for evaluation)
X, y = load_data(DATA_PATH)
if X.size == 0 or y.size == 0:
    print("ERROR: No data to evaluate. Exiting.")
    exit()

y_encoded = le.transform(y)
y_pred = clf.predict(X)

print("Classification Report:\n")
print(classification_report(y_encoded, y_pred, target_names=le.classes_))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_encoded, y_pred))