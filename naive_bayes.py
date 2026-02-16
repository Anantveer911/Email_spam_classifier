import os
import joblib
import numpy as np
from scipy import sparse
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Paths
model_dir = 'models'
os.makedirs(model_dir, exist_ok=True)
model_path = os.path.join(model_dir, 'naive_bayes_model.pkl')

# Load TF-IDF features and labels
X = sparse.load_npz('data/tfidf_features.npz')
labels = np.load('data/labels.npy', allow_pickle=True)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# Load existing model or create new
if os.path.exists(model_path):
    print(f"Loading existing Naive Bayes model from {model_path}")
    nb_model = joblib.load(model_path)
else:
    print("Creating new Naive Bayes model")
    nb_model = MultinomialNB()

# Ensure all classes specified for incremental fitting
classes = np.unique(labels)

# Perform incremental training
nb_model.partial_fit(X_train, y_train, classes=classes)

# Predict and evaluate
y_pred = nb_model.predict(X_test)
print("Naive Bayes Classification Report:")
print(classification_report(y_test, y_pred))

# Save updated model
joblib.dump(nb_model, model_path)
print(f"Naive Bayes model saved to {model_path}")
