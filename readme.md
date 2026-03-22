# Dibuat oleh : Faisal Putra M

# Student Score Prediction API

## Deskripsi

Aplikasi ini adalah API sederhana berbasis FastAPI untuk memprediksi nilai siswa berdasarkan jumlah jam belajar menggunakan model Machine Learning (Linear Regression). Setiap prediksi yang dilakukan akan disimpan ke database SQLite.

## Fitur

* Prediksi nilai siswa berdasarkan jam belajar
* Menyimpan log prediksi ke SQLite
* Dokumentasi otomatis menggunakan Swagger UI
* Bisa dijalankan di Docker
* dashboard sederhana di http://localhost:8000/ui

## Struktur Folder


tugas-besar/
├── data/
│   └── score.csv
├── model/
│   └── my\_model.pkl
├── app.py
├── train\_model.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
└── readme.md

