import os

DATA_PATH = r"C:\Users\kunal\Desktop\Emotion-Recognition\data\RAVDESS"

wav_files = []
for root, dirs, files in os.walk(DATA_PATH):
    for file in files:
        if file.lower().endswith(".wav"):
            wav_files.append(os.path.join(root, file))

print(f"Total WAV files found: {len(wav_files)}")
if len(wav_files) > 0:
    print("First 10 files:")
    print("\n".join(wav_files[:10]))