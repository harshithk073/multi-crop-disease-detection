import gdown
import os

FILE_ID = "1t3Lue34fzjrXe4ZksHPGG20o1OjqmNz9"
OUTPUT = "plant_disease_model.tflite"

url = f"https://drive.google.com/uc?id={FILE_ID}"
gdown.download(url, OUTPUT, quiet=False)

if os.path.exists(OUTPUT):
    size_mb = os.path.getsize(OUTPUT) / (1024 * 1024)
    print(f"✅ Model downloaded: {size_mb:.2f} MB")
else:
    print("❌ Model download failed")
