import os
import pickle
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Paths and constants (relative to backend directory)
MODEL_DIR = '../models'
DATA_CSV = '../data/Spam_Emails_data_cleaned.csv'
TFIDF_VECTORIZER_PATH = '../data/tfidf_vectorizer.pkl'
LSTM_TOKENIZER_PATH = os.path.join(MODEL_DIR, 'lstm_tokenizer.pkl')
META_MODEL_PATH = os.path.join(MODEL_DIR, 'stacking_meta_model.pkl')
NB_MODEL_PATH = os.path.join(MODEL_DIR, 'naive_bayes_model.pkl')
RF_MODEL_PATH = os.path.join(MODEL_DIR, 'random_forest_model.pkl')
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, 'lstm_model.h5')

MAX_LEN = 100

def load_data():
    df = pd.read_csv(DATA_CSV)
    df = df[df['label'].str.lower() != 'label']
    label_map = {'Ham': 0, 'Spam': 1}
    df['label'] = df['label'].map(label_map)
    df = df.dropna(subset=['label'])
    texts = df['clean_text'].astype(str).tolist()
    labels = df['label'].astype(int).values
    return texts, labels

def preprocess_texts(texts, tfidf_vectorizer, lstm_tokenizer):
    X_tfidf = tfidf_vectorizer.transform(texts)
    sequences = lstm_tokenizer.texts_to_sequences(texts)
    X_seq = pad_sequences(sequences, maxlen=MAX_LEN)
    return X_tfidf, X_seq

def main():
    # Load base models and preprocessors
    with open(TFIDF_VECTORIZER_PATH, 'rb') as f:
        tfidf_vectorizer = pickle.load(f)
    with open(LSTM_TOKENIZER_PATH, 'rb') as f:
        lstm_tokenizer = pickle.load(f)
    nb_model = joblib.load(NB_MODEL_PATH)
    rf_model = joblib.load(RF_MODEL_PATH)
    lstm_model = load_model(LSTM_MODEL_PATH)
    lstm_model.compile(optimizer='adam', loss='binary_crossentropy')  # Fix warning

    # Load training data
    texts, labels = load_data()
    X_tfidf, X_seq = preprocess_texts(texts, tfidf_vectorizer, lstm_tokenizer)

    # Get base model probabilities
    nb_probs = nb_model.predict_proba(X_tfidf)[:, 1]
    rf_probs = rf_model.predict_proba(X_tfidf)[:, 1]
    lstm_probs = lstm_model.predict(X_seq).reshape(-1)

    # Prepare stacking features
    stack_features = np.vstack([nb_probs, rf_probs, lstm_probs]).T

    # Load or initialize SGDClassifier meta-model
    if os.path.exists(META_MODEL_PATH):
        with open(META_MODEL_PATH, 'rb') as f:
            meta_model = pickle.load(f)
        print("Loaded existing stacking meta-model for incremental training.")
    else:
        meta_model = SGDClassifier(loss='log_loss', max_iter=1000, tol=1e-3)
        print("Created new stacking meta-model.")

    # Initialize or incrementally train meta-model
    if not hasattr(meta_model, 'coef_'):
        meta_model.partial_fit(stack_features, labels, classes=np.array([0,1]))
        print("Initialized new meta-model with partial_fit.")
    else:
        meta_model.partial_fit(stack_features, labels)
        print("Incrementally trained meta-model on new data with partial_fit.")

    # Save updated meta-model
    with open(META_MODEL_PATH, 'wb') as f:
        pickle.dump(meta_model, f)
    print(f"Meta-model saved to {META_MODEL_PATH}")

if __name__ == "__main__":
    main()
