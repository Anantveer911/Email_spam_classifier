import numpy as np
from scipy import sparse
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# Load vectorized data and labels
X = sparse.load_npz('data/tfidf_features.npz')
labels = np.load('data/labels.npy', allow_pickle=True)  # allow_pickle=True to fix error

with open('data/tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# Initialize and train Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Predict and evaluate
y_pred_rf = rf_model.predict(X_test)
print("Random Forest Classification Report:")
print(classification_report(y_test, y_pred_rf))


# Save the trained Random Forest model
joblib.dump(rf_model, 'models/random_forest_model.pkl')

print("Random Forest model saved successfully in the 'models' folder.")

