import pandas as pd

# Load first 10 rows from CSV
df = pd.read_csv('data/Spam_Emails_data_cleaned.csv')

# Print first 10 rows
print(df.head(10))
