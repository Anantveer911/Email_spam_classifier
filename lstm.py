import os
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.optimizers import Adam

# Parameters
max_words = 5000
max_len = 100

# Specify model filename
model_name = 'lstm_model'
model_path = f'models/{model_name}.h5'
tokenizer_path = 'models/lstm_tokenizer.pkl'

# Load dataset with header
df = pd.read_csv('data/Spam_Emails_data_cleaned.csv')

# Remove duplicate header rows accidentally in data
df = df[df['label'].str.lower() != 'label']

# Map string labels to numeric values
label_mapping = {'Ham': 0, 'Spam': 1}
df['label'] = df['label'].map(label_mapping)

# Drop rows with unmapped labels (if any)
df = df.dropna(subset=['label'])

# Prepare input texts and numeric labels
texts = df['clean_text'].astype(str).tolist()
labels = df['label'].astype(float).values

# Create tokenizer and save it
tokenizer = Tokenizer(num_words=max_words)
tokenizer.fit_on_texts(texts)

with open(tokenizer_path, 'wb') as f:
    pickle.dump(tokenizer, f)
print(f"Tokenizer saved to {tokenizer_path}")

# Tokenize and pad sequences
sequences = tokenizer.texts_to_sequences(texts)
X_seq = pad_sequences(sequences, maxlen=max_len)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_seq, labels, test_size=0.2, random_state=42)

# Load existing model or build new one
if os.path.exists(model_path):
    print(f"Loading existing model from {model_path}")
    model = load_model(model_path)
else:
    print("Building new LSTM model...")
    model = Sequential([
        Embedding(input_dim=max_words, output_dim=128, input_length=max_len),
        LSTM(64, dropout=0.2, recurrent_dropout=0.2),
        Dense(1, activation='sigmoid')
    ])
    model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])

# Train/fine-tune model
model.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.1)

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy:.4f}")

# Ensure models directory exists
os.makedirs('models', exist_ok=True)

# Save model
model.save(model_path)
print(f"Model saved to {model_path}")
