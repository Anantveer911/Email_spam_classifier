import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load cleaned data
df = pd.read_csv('data/Spam_Emails_data_cleaned.csv')

# Extract texts and labels
texts = df['clean_text'].astype(str).tolist()
labels = df['label'].values

# Create TF-IDF Vectorizer
vectorizer = TfidfVectorizer(
    max_features=5000,            # Limit vocabulary size if needed
    stop_words='english',         # Remove English stopwords
    ngram_range=(1,2)             # Use unigrams and bigrams (optional, improves performance sometimes)
)

# Fit and transform the text data
X = vectorizer.fit_transform(texts)

# Save the features, labels, and vectorizer
from scipy import sparse
import numpy as np
import pickle

sparse.save_npz('data/tfidf_features.npz', X)
np.save('data/labels.npy', labels)
with open('data/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("Data and vectorizer saved successfully.")