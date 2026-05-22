import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load data
data = pd.read_csv("news.csv")

# Input and output
X = data['text']
y = data['label']

# Vectorization
vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()

model.fit(X_vectorized, y)

# UI
st.title("Fake News Detector")

user_input = st.text_area(
    "Enter News Headline"
)

if st.button("Predict"):

    input_vectorized = vectorizer.transform(
        [user_input]
    )

    prediction = model.predict(
        input_vectorized
    )

    st.success(
        f"Prediction: {prediction[0]}"
    )