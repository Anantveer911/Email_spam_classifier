Email Spam Classifier Flask Application
======================================

Project Description:
--------------------
This application is a Flask-based web app that authenticates users with Google OAuth 2.0 and fetches their Gmail emails.
It classifies emails as spam or not spam using an ensemble of machine learning and deep learning models:
- Naive Bayes
- Random Forest
- LSTM Neural Network
The final prediction is made by a stacking meta-model combining these base classifiers.

Directory Structure:
--------------------
- app.py                       : Main Flask app with authentication, email fetching, classification.
- client_secrets.json          : Google OAuth 2.0 credentials file (NOT included in repo for security).
- models/                      : Contains pretrained models and tokenizer files.
- data/                        : Contains TF-IDF vectorizer file for feature extraction.
- requirements.txt             : Python dependencies.
- README.txt                   : This documentation.

Setup Instructions:
-------------------
1. Download client_secrets.json from Google Cloud Console and place it in the project root.
2. Create and activate a Python virtual environment.
3. Install the dependencies by running:
   pip install -r requirements.txt
4. Run the application:
   python app.py
5. Open a browser and visit http://localhost:5000
6. Login with your Google account to authorize Gmail read access.
7. Click “Fetch & Classify Latest” to analyze your recent emails.

Security Notes:
---------------
- Do NOT commit client_secrets.json or any sensitive info to version control.
- This app allows insecure HTTP for local dev only. Use HTTPS for production deployments.

Known Issues & Troubleshooting:
-------------------------------
- redirect_uri_mismatch error: Make sure redirect URI in Google API console exactly matches the app's.
- InsecureTransportError: Set OAUTHLIB_INSECURE_TRANSPORT=1 environment variable during local dev.
- Feature mismatch error in stacking model: The app correctly uses base model outputs as stacking inputs.
- Ensure all models and vectorizer files exist in their respective folders.

Contact:
--------
For support, contact the project maintainer or open issues on the project repository.
