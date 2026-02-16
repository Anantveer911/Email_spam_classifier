import os
import json
import pickle
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any
import math

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')
STATIC_METRICS_DIR = os.path.join(BASE_DIR, 'app', 'static', 'metrics')

MAX_LEN = 100


def ensure_dirs() -> None:
    os.makedirs(STATIC_METRICS_DIR, exist_ok=True)


def load_artifacts():
    with open(os.path.join(DATA_DIR, 'tfidf_vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)

    with open(os.path.join(MODELS_DIR, 'lstm_tokenizer.pkl'), 'rb') as f:
        lstm_tokenizer = pickle.load(f)

    nb_model = joblib.load(os.path.join(MODELS_DIR, 'naive_bayes_model.pkl'))
    rf_model = joblib.load(os.path.join(MODELS_DIR, 'random_forest_model.pkl'))
    meta_model = joblib.load(os.path.join(MODELS_DIR, 'stacking_meta_model.pkl'))
    lstm_model = load_model(os.path.join(MODELS_DIR, 'lstm_model.h5'))

    return vectorizer, lstm_tokenizer, nb_model, rf_model, meta_model, lstm_model


def load_dataset():
    csv_path = os.path.join(DATA_DIR, 'Spam_Emails_data_cleaned.csv')
    df = pd.read_csv(csv_path)
    # Drop any duplicate header rows
    if 'label' in df.columns:
        df = df[df['label'].str.lower() != 'label']
    label_map = {'Ham': 0, 'Spam': 1}
    df['label'] = df['label'].map(label_map)
    df = df.dropna(subset=['label'])
    texts = df['clean_text'].astype(str).tolist()
    y_true = df['label'].astype(int).values
    return texts, y_true


def compute_metrics_for_model(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr, tpr, roc_thresh = roc_curve(y_true, y_prob)
    pr_prec, pr_rec, pr_thresh = precision_recall_curve(y_true, y_prob)
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_true, y_prob)),
        'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)},
        # Do not include ROC thresholds (first value can be inf), not needed for UI
        'roc_curve': {'fpr': fpr.tolist(), 'tpr': tpr.tolist()},
        'pr_curve': {'precision': pr_prec.tolist(), 'recall': pr_rec.tolist()},
    }
    return metrics


def main():
    ensure_dirs()

    texts, y_true = load_dataset()
    vectorizer, lstm_tokenizer, nb_model, rf_model, meta_model, lstm_model = load_artifacts()

    X_tfidf = vectorizer.transform(texts)
    sequences = lstm_tokenizer.texts_to_sequences(texts)
    X_seq = pad_sequences(sequences, maxlen=MAX_LEN)

    nb_prob = nb_model.predict_proba(X_tfidf)[:, 1]
    rf_prob = rf_model.predict_proba(X_tfidf)[:, 1]
    lstm_prob = lstm_model.predict(X_seq).reshape(-1)

    # Meta model uses probabilities from base models as features
    meta_features = np.vstack([nb_prob, lstm_prob, rf_prob]).T
    meta_prob = meta_model.predict_proba(meta_features)[:, 1]

    results = {
        'naive_bayes': compute_metrics_for_model(y_true, nb_prob),
        'random_forest': compute_metrics_for_model(y_true, rf_prob),
        'lstm': compute_metrics_for_model(y_true, lstm_prob),
        'meta_model': compute_metrics_for_model(y_true, meta_prob),
    }

    def sanitize(obj):
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        if isinstance(obj, (np.generic,)):
            obj = obj.item()
        if isinstance(obj, float):
            if not math.isfinite(obj):
                return None
            return obj
        return obj

    results = sanitize(results)

    # Save JSON summary for frontend
    metrics_json_path = os.path.join(STATIC_METRICS_DIR, 'metrics.json')
    with open(metrics_json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, allow_nan=False)

    print(f"Saved metrics JSON to {metrics_json_path}")


if __name__ == '__main__':
    main()


