import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


nltk.download('stopwords')

# Load Data
df = pd.read_csv('data/Spam_Emails_data.csv', header=None, names=['label', 'text'])

# Initialize tools
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def clean_email(text):
    # Convert to lower case
    text = text.lower()
    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', ' ', text, flags=re.MULTILINE)
    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' ', text)
    # Remove numbers
    text = re.sub(r'\d+', ' ', text)
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Tokenize and remove stopwords
    words = text.split()
    words = [w for w in words if w not in stop_words]
    # Apply stemming
    words = [stemmer.stem(w) for w in words]
    # Join back into a single string
    return ' '.join(words)

# Apply cleaning to all emails
df['clean_text'] = df['text'].astype(str).apply(clean_email)

# Keep only relevant columns
df = df[['label', 'clean_text']]

# Save cleaned data (optional)
df.to_csv('data/Spam_Emails_data_cleaned.csv', index=False)

print(df.head())
