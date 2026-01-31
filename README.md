# GAN-Based Fraud Detection System

This project implements a GAN-augmented fraud detection system for banking transactions.

## Features

- GAN-based synthetic fraud generation
- RandomForest fraud classification
- Improved fraud recall
- Streamlit GUI for real-time prediction

## How to Run

### 1) Clone the repository (beginner Git)

```bash
git clone <REPOSITORY_URL>
cd GAN-Based-Financial-Fraud-Detection-System
```
### 2) Create & activate a Python virtual environment
```
python -m venv .venv
.venv\Scripts\activate
```
### 3) Install Python dependencies
```
pip install -r requirements.txt
```
### 4) Import CSV into MongoDB
```
python scripts/csv_to_mongo.py
```
### 5) Generate synthetic fraud with the GAN
```
python src/gan_fraud_generator.py
```
### 6) Evaluate baseline vs augmented (optional)
```
python src/rf_comparision.py
```
### 7) Train & save the final Random Forest model
```
python src/train_and_save_model.py
```
### 8) Start the Flask backend server
```
python src/server.py
```
### 9) Serve the frontend demo (new terminal)
```
python -m http.server 8000

Open a browser and navigate to:
http://localhost:8000/Frontend
```