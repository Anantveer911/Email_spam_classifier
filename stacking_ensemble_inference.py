import os
import pickle
import joblib
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Paths (relative to backend directory)
MODEL_DIR = '../models'
TFIDF_VECTORIZER_PATH = '../data/tfidf_vectorizer.pkl'
LSTM_TOKENIZER_PATH = os.path.join(MODEL_DIR, 'lstm_tokenizer.pkl')
META_MODEL_PATH = os.path.join(MODEL_DIR, 'stacking_meta_model.pkl')
NB_MODEL_PATH = os.path.join(MODEL_DIR, 'naive_bayes_model.pkl')
RF_MODEL_PATH = os.path.join(MODEL_DIR, 'random_forest_model.pkl')
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, 'lstm_model.h5')

MAX_LEN = 100

def predict(texts):
    with open(TFIDF_VECTORIZER_PATH, 'rb') as f:
        tfidf_vectorizer = pickle.load(f)
    with open(LSTM_TOKENIZER_PATH, 'rb') as f:
        lstm_tokenizer = pickle.load(f)
    nb_model = joblib.load(NB_MODEL_PATH)
    rf_model = joblib.load(RF_MODEL_PATH)
    lstm_model = load_model(LSTM_MODEL_PATH)
    lstm_model.compile(optimizer='adam', loss='binary_crossentropy')
    meta_model = pickle.load(open(META_MODEL_PATH, 'rb'))

    X_tfidf = tfidf_vectorizer.transform(texts)
    sequences = lstm_tokenizer.texts_to_sequences(texts)
    X_seq = pad_sequences(sequences, maxlen=MAX_LEN)
    nb_probs = nb_model.predict_proba(X_tfidf)[:, 1]
    rf_probs = rf_model.predict_proba(X_tfidf)[:, 1]
    lstm_probs = lstm_model.predict(X_seq).reshape(-1)
    stacked_features = np.vstack([nb_probs, rf_probs, lstm_probs]).T
    final_preds = meta_model.predict(stacked_features)
    return final_preds

if __name__ == "__main__":
    # Read entire email text from file named 'email_to_classify.txt' in the current directory
    input_file = 'email_to_classify.txt'
    if not os.path.exists(input_file):
        print(f"File '{input_file}' not found in the current directory.")
        exit(1)
    with open(input_file, 'r', encoding='utf-8') as f:
        email_text = f.read().strip()

    # Predict spam or ham
    predictions = predict([email_text])
    label_map_reverse = {0: 'Ham (Not Spam)', 1: 'Spam'}
    print(f"Prediction for the email in '{input_file}': {label_map_reverse[int(predictions[0])]}")
