import os
import pickle
import joblib
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# Globals for models
lstm_model = None
lstm_tokenizer = None
naive_bayes_model = None
random_forest_model = None
stacking_meta_model = None
ml_vectorizer = None

MAX_LEN = 100


def load_models() -> None:
    global lstm_model, lstm_tokenizer, naive_bayes_model, random_forest_model, stacking_meta_model, ml_vectorizer

    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    model_dir = os.path.join(base_dir, 'models')
    data_dir = os.path.join(base_dir, 'data')

    lstm_model_path = os.path.join(model_dir, 'lstm_model.h5')
    tokenizer_path = os.path.join(model_dir, 'lstm_tokenizer.pkl')
    nb_model_path = os.path.join(model_dir, 'naive_bayes_model.pkl')
    rf_model_path = os.path.join(model_dir, 'random_forest_model.pkl')
    stacking_model_path = os.path.join(model_dir, 'stacking_meta_model.pkl')
    vectorizer_path = os.path.join(data_dir, 'tfidf_vectorizer.pkl')

    # Load artifacts
    lstm_model_loaded = load_model(lstm_model_path)
    with open(tokenizer_path, 'rb') as f:
        tokenizer_loaded = pickle.load(f)

    nb_model_loaded = joblib.load(nb_model_path)
    rf_model_loaded = joblib.load(rf_model_path)
    stacking_model_loaded = joblib.load(stacking_model_path)

    with open(vectorizer_path, 'rb') as f:
        vectorizer_loaded = pickle.load(f)

    # Assign only when successful
    globals()['lstm_model'] = lstm_model_loaded
    globals()['lstm_tokenizer'] = tokenizer_loaded
    globals()['naive_bayes_model'] = nb_model_loaded
    globals()['random_forest_model'] = rf_model_loaded
    globals()['stacking_meta_model'] = stacking_model_loaded
    globals()['ml_vectorizer'] = vectorizer_loaded


def predict_spam_lstm_raw_probs(texts):
    sequences = lstm_tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=MAX_LEN)
    preds = lstm_model.predict(padded)
    return preds.flatten()


def predict_spam_ml(texts):
    X = ml_vectorizer.transform(texts)

    nb_pred_proba = naive_bayes_model.predict_proba(X)[:, 1]
    rf_pred_proba = random_forest_model.predict_proba(X)[:, 1]
    lstm_pred_proba = predict_spam_lstm_raw_probs(texts)

    meta_features = np.vstack((nb_pred_proba, lstm_pred_proba, rf_pred_proba)).T
    preds = stacking_meta_model.predict(meta_features)
    return ['spam' if p == 1 else 'not spam' for p in preds]


def get_all_model_probabilities(texts):
    """Get probabilities from all individual models and meta model"""
    X = ml_vectorizer.transform(texts)
    
    # Get individual model probabilities
    nb_pred_proba = naive_bayes_model.predict_proba(X)[:, 1]
    rf_pred_proba = random_forest_model.predict_proba(X)[:, 1]
    lstm_pred_proba = predict_spam_lstm_raw_probs(texts)
    
    # Get meta model probability
    meta_features = np.vstack((nb_pred_proba, lstm_pred_proba, rf_pred_proba)).T
    meta_pred_proba = stacking_meta_model.predict_proba(meta_features)[:, 1]
    
    return {
        'naive_bayes': nb_pred_proba,
        'random_forest': rf_pred_proba,
        'lstm': lstm_pred_proba,
        'meta_model': meta_pred_proba
    }


def get_meta_model_probability(texts):
    """Get only the meta model probability"""
    X = ml_vectorizer.transform(texts)
    
    nb_pred_proba = naive_bayes_model.predict_proba(X)[:, 1]
    rf_pred_proba = random_forest_model.predict_proba(X)[:, 1]
    lstm_pred_proba = predict_spam_lstm_raw_probs(texts)
    
    meta_features = np.vstack((nb_pred_proba, lstm_pred_proba, rf_pred_proba)).T
    meta_pred_proba = stacking_meta_model.predict_proba(meta_features)[:, 1]
    
    return meta_pred_proba


