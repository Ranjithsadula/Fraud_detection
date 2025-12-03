# app.py
import os
from flask import Flask, render_template, request, redirect, url_for
import joblib
import pandas as pd
from datetime import datetime

app = Flask(__name__)
MODEL_PATH = "models/model.pkl"

# Load model pipeline (includes preprocessing)
if not os.path.exists(MODEL_PATH):
    raise RuntimeError("Model not found. Run `python train_model.py` first to train and save the model.")

model = joblib.load(MODEL_PATH)

PAYMENT_TYPES = ['card','upi','netbanking','wallet','cash_out','bank_transfer']

@app.route("/")
def home():
    return redirect(url_for('predict'))

@app.route("/predict", methods=['GET'])
def predict():
    return render_template("predict.html", payment_types=PAYMENT_TYPES)

@app.route("/predict", methods=['POST'])
def do_predict():
    # Read form inputs
    trans_id = request.form.get('transaction_id') or f"TXN{int(datetime.now().timestamp())}"
    amount = float(request.form.get('amount') or 0)
    sender_old = float(request.form.get('sender_old_balance') or 0)
    sender_new = float(request.form.get('sender_new_balance') or 0)
    receiver_old = float(request.form.get('receiver_old_balance') or 0)
    receiver_new = float(request.form.get('receiver_new_balance') or 0)
    transaction_time_str = request.form.get('transaction_time') or datetime.now().isoformat()
    try:
        transaction_time = pd.to_datetime(transaction_time_str)
    except Exception:
        transaction_time = pd.to_datetime(datetime.now())
    transaction_frequency = int(request.form.get('transaction_frequency') or 0)
    geo_mismatch = request.form.get('geo_mismatch') or 'No'
    same_bank = request.form.get('same_bank') or 'No'
    payment_type = request.form.get('payment_type') or 'card'

    # Build dataframe row for model
    X = pd.DataFrame([{
        'amount': amount,
        'sender_old_balance': sender_old,
        'sender_new_balance': sender_new,
        'receiver_old_balance': receiver_old,
        'receiver_new_balance': receiver_new,
        'transaction_frequency': transaction_frequency,
        'geo_mismatch': geo_mismatch,
        'same_bank': same_bank,
        'payment_type': payment_type,
        'hour': transaction_time.hour,
        'dayofweek': transaction_time.dayofweek
    }])

    score = model.predict_proba(X)[0][1] if hasattr(model, "predict_proba") else model.predict(X)[0]
    pred = model.predict(X)[0]
    probability = float(score) if hasattr(model, "predict_proba") else float(pred)

    result = "Fraud" if pred == 1 else "Legitimate"

    details = {
        'transaction_id': trans_id,
        'amount': amount,
        'sender_old_balance': sender_old,
        'sender_new_balance': sender_new,
        'receiver_old_balance': receiver_old,
        'receiver_new_balance': receiver_new,
        'transaction_time': transaction_time.isoformat(),
        'transaction_frequency': transaction_frequency,
        'geo_mismatch': geo_mismatch,
        'same_bank': same_bank,
        'payment_type': payment_type,
        'probability': round(probability, 4),
        'result': result
    }

    return render_template("result.html", details=details)

@app.route("/receipt/<transaction_id>")
def receipt(transaction_id):
    # In a production app you would fetch transaction details from a DB
    # For demo, accept query params
    args = request.args
    details = {
        'transaction_id': transaction_id,
        'amount': args.get('amount','0'),
        'payment_type': args.get('payment_type','unknown'),
        'transaction_time': args.get('transaction_time', datetime.now().isoformat()),
        'result': args.get('result','Unknown'),
        'probability': args.get('probability','0')
    }
    return render_template("receipt.html", details=details)

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
