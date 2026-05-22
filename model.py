import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("news.csv")

# Input and output
X = data['text']
y = data['label']

# Convert text to numbers
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# Create model
model = LogisticRegression()

# Train model
model.fit(X_vectorized, y)

# Test prediction
news = ["Aliens are living inside the moon"]

news_vectorized = vectorizer.transform(news)

prediction = model.predict(news_vectorized)

print("Prediction:", prediction[0])