from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import sqlite3
import joblib
import os
from datetime import datetime

# Lokasi model dan database
MODEL_PATH = "model/my_model.pkl"
DB_PATH = "predictions.db"

# Buat aplikasi FastAPI
app = FastAPI(
    title="Student Score Prediction API",
    description="API sederhana untuk memprediksi nilai siswa berdasarkan jam belajar",
    version="1.0.0"
)

# Variabel global model
model = None


# =========================
# Schema input/output
# =========================
class PredictionRequest(BaseModel):
    study_hours: float = Field(..., gt=0, example=5.5)


class PredictionResponse(BaseModel):
    study_hours: float
    predicted_score: float
    created_at: str


# =========================
# Fungsi database
# =========================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            study_hours REAL NOT NULL,
            predicted_score REAL NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def save_prediction(study_hours: float, predicted_score: float, created_at: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO prediction_logs (study_hours, predicted_score, created_at)
        VALUES (?, ?, ?)
    """, (study_hours, predicted_score, created_at))
    conn.commit()
    conn.close()


def get_history(limit: int = 20):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, study_hours, predicted_score, created_at
        FROM prediction_logs
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()

    results = []
    for row in rows:
        results.append({
            "id": row[0],
            "study_hours": row[1],
            "predicted_score": row[2],
            "created_at": row[3]
        })
    return results


# =========================
# Saat aplikasi startup
# =========================
@app.on_event("startup")
def startup_event():
    global model

    init_db()

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Model file tidak ditemukan di '{MODEL_PATH}'. "
            "Jalankan train_model.py terlebih dahulu."
        )

    model = joblib.load(MODEL_PATH)


# =========================
# Endpoint utama
# =========================
@app.get("/")
def root():
    return {
        "message": "Student Score Prediction API is running",
        "docs": "/docs"
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(data: PredictionRequest):
    global model

    if model is None:
        raise HTTPException(status_code=500, detail="Model belum dimuat.")

    try:
        prediction = model.predict([[data.study_hours]])
        predicted_score = float(prediction[0])
        created_at = datetime.utcnow().isoformat()

        save_prediction(data.study_hours, predicted_score, created_at)

        return PredictionResponse(
            study_hours=data.study_hours,
            predicted_score=round(predicted_score, 2),
            created_at=created_at
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal melakukan prediksi: {str(e)}")


@app.get("/history")
def history(limit: int = 20):
    return {
        "data": get_history(limit)
    }

@app.get("/ui", response_class=HTMLResponse)
def ui_form():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Prediksi Nilai Siswa</title>
        <style>
            body { 
                font-family: Arial, sans-serif; 
                margin: 40px; 
                background: #f2f2f2;
            }
            .container {
                background: white;
                padding: 20px;
                width: 350px;
                border-radius: 8px;
                box-shadow: 0 0 10px rgba(0,0,0,0.1);
                margin: auto;
            }
            input {
                width: 100%;
                padding: 10px;
                margin-top: 10px;
                font-size: 16px;
            }
            button {
                width: 100%;
                padding: 10px;
                margin-top: 20px;
                font-size: 18px;
                background-color: #4CAF50;
                color: white;
                border: none;
                cursor: pointer;
                border-radius: 5px;
            }
            button:hover {
                background-color: #45a049;
            }
            #result {
                margin-top: 20px;
                font-size: 18px;
                font-weight: bold;
                color: #333;
                text-align: center;
            }
        </style>
    </head>

    <body>
        <div class="container">
            <h2>Prediksi Nilai Berdasarkan Jam Belajar</h2>
            <input type="number" id="hours" placeholder="Masukkan jam belajar..." />

            <button onclick="predict()">Prediksi</button>

            <div id="result"></div>
        </div>

        <script>
            async function predict() {
                const hours = document.getElementById("hours").value;
                if (!hours) {
                    alert("Masukkan jam belajar terlebih dahulu!");
                    return;
                }

                const response = await fetch("/predict", {
                    method: "POST",
                    headers: {
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({ study_hours: parseFloat(hours) })
                });

                const data = await response.json();

                document.getElementById("result").innerHTML =
                    "Prediksi Nilai: <br><span style='font-size: 24px; color: blue;'>" 
                    + data.predicted_score +
                    "</span>";
            }
        </script>
    </body>
    </html>
    """