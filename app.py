import streamlit as st
import pandas as pd
import re
import nltk
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Download stopwords if not already present
nltk.download('stopwords')
stopwords = nltk.corpus.stopwords.words('english')
stem = PorterStemmer()

def stemming(text):
    tokens = nltk.word_tokenize(text)
    stemmed = [stem.stem(token) for token in tokens if token not in stopwords]
    return " ".join(stemmed)

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Load and preprocess data
@st.cache_data
def train_model():
    df = pd.read_csv("train.csv")
    df = df.fillna("")
    df['content'] = df['author'] + " " + df['title']
    df['content'] = df['content'].apply(stemming)
    df['content'] = df['content'].apply(preprocess_text)
    x = df['content'].values
    y = df['label'].values
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(x)
    model = LogisticRegression()
    model.fit(X, y)
    return model, vectorizer

model, vectorizer = train_model()

st.title("Fake News Detection")

user_input = st.text_area("Enter news content (author + title):")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        processed = stemming(user_input)
        processed = preprocess_text(processed)
        vect_input = vectorizer.transform([processed])
        prediction = model.predict(vect_input)[0]
        if prediction == 1:
            st.error("Prediction: Fake News")
        else:
            st.success("Prediction: Real News")