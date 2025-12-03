# train_model.py
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
from datetime import datetime
import random

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

DATA_PATH = "data/transactions_sample.csv"
MODEL_PATH = "models/model.pkl"
PREP_PATH = "models/preprocessor.pkl"

def generate_synthetic(n=5000, path=DATA_PATH):
    rng = np.random.default_rng(42)
    payment_types = ['card', 'upi', 'netbanking', 'wallet', 'cash_out', 'bank_transfer']
    rows = []
    for i in range(n):
        trans_id = f"TXN{100000 + i}"
        amount = float(np.round(rng.normal(1500, 1200) + abs(rng.normal(0, 400)), 2))
        amount = max(1.0, amount)
        sender_old_bal = float(np.round(rng.normal(5000, 4000) + 1000,2))
        sender_new_bal = sender_old_bal - amount + rng.normal(0, 50)
        receiver_old_bal = float(np.round(rng.normal(3000, 3000) + 500,2))
        receiver_new_bal = receiver_old_bal + amount + rng.normal(0, 50)
        transaction_time = datetime(2023, rng.integers(1,13), rng.integers(1,28), rng.integers(0,24), rng.integers(0,60))
        transaction_frequency = rng.integers(0,30)  # per week or so
        geo_mismatch = rng.choice(['Yes','No'], p=[0.07, 0.93])
        same_bank = rng.choice(['Yes','No'], p=[0.5,0.5])
        payment_type = rng.choice(payment_types)
        # Basic fraud label rule for synthetic: large amount + geo_mismatch + low prior balance => more likely fraud
        risk_score = (amount > 5000) * 1.5 + (geo_mismatch == 'Yes')*1.3 + (transaction_frequency>20)*0.8 + (sender_old_bal < 100)*1.2
        # add randomness
        is_fraud = int((risk_score + rng.normal(0,0.9)) > 1.6)
        rows.append({
            'transaction_id': trans_id,
            'amount': amount,
            'sender_old_balance': sender_old_bal,
            'sender_new_balance': sender_new_bal,
            'receiver_old_balance': receiver_old_bal,
            'receiver_new_balance': receiver_new_bal,
            'transaction_time': transaction_time.isoformat(),
            'transaction_frequency': transaction_frequency,
            'geo_mismatch': geo_mismatch,
            'same_bank': same_bank,
            'payment_type': payment_type,
            'is_fraud': is_fraud
        })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"Synthetic dataset saved to {path}")

def load_or_generate():
    if not os.path.exists(DATA_PATH):
        print("Generating synthetic dataset...")
        generate_synthetic(5000)
    df = pd.read_csv(DATA_PATH, parse_dates=['transaction_time'])
    return df

def preprocess_and_train(df):
    # feature engineering: extract hour and day of week
    df['hour'] = df['transaction_time'].dt.hour
    df['dayofweek'] = df['transaction_time'].dt.dayofweek

    X = df[['amount','sender_old_balance','sender_new_balance','receiver_old_balance','receiver_new_balance',
            'transaction_frequency','geo_mismatch','same_bank','payment_type','hour','dayofweek']]
    y = df['is_fraud']

    numeric_features = ['amount','sender_old_balance','sender_new_balance','receiver_old_balance','receiver_new_balance',
                        'transaction_frequency','hour','dayofweek']
    categorical_features = ['geo_mismatch','same_bank','payment_type']

    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

    pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipeline.fit(X_train, y_train)
    print("Training complete.")
    acc = pipeline.score(X_test, y_test)
    print(f"Test accuracy: {acc:.4f}")

    # save both pipeline (contains preprocessor inside)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

if __name__ == "__main__":
    df = load_or_generate()
    preprocess_and_train(df)
