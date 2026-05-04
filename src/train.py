import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.preprocess import clean_text

# Load dataset
df = pd.read_csv('data/reviews.csv')

# Clean text
df['review'] = df['review'].apply(clean_text)

# Features & labels
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['review'])
y = df['sentiment']

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open('model/sentiment_model.pkl', 'wb'))
pickle.dump(vectorizer, open('model/vectorizer.pkl', 'wb'))

print("✅ Model trained and saved!")