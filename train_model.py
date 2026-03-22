import os
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

# Path dataset dan model
DATA_PATH = "data/score.csv"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "my_model.pkl")

# Baca dataset CSV
df = pd.read_csv(DATA_PATH)

# Ambil fitur (X) dan target (y)
x = df[["Hours"]]
y = df["Scores"]

# Buat model regresi linear
model = LinearRegression()

# Latih model
model.fit(x, y)

# Pastikan folder model ada
os.makedirs(MODEL_DIR, exist_ok=True)

# Simpan model ke file .pkl
joblib.dump(model, MODEL_PATH)

print("Model berhasil disimpan di:", MODEL_PATH)