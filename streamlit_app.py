import streamlit as st
import pandas as pd
import os

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="TruthGuard",
    page_icon="📰",
    layout="wide"
)

st.title("📰 TruthGuard")
st.subheader("AI-Based Fake News Detection System")

st.write(
    "Analyze news articles using a machine-learning model."
)

# Load trained model
@st.cache_resource
def train_model():

    if not os.path.exists("news.csv"):
        return None

    data = pd.read_csv("news.csv")

    data = data.dropna(subset=["text", "label"])

    data["label"] = data["label"].str.upper()

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=10000
        )),

        ("classifier", LogisticRegression(
            max_iter=1000
        ))
    ])

    model.fit(data["text"], data["label"])

    return model


model = train_model()

st.divider()

st.header("🔍 News Verification")

news = st.text_area(
    "Paste your news article:",
    height=200,
    placeholder="Enter news content here..."
)

if st.button("Analyze News"):

    if not news.strip():

        st.warning("Please enter a news article.")

    elif len(news.split()) < 5:

        st.warning("Please enter a longer news article.")

    elif model is None:

        st.error(
            "Dataset not found. Please add news.csv "
            "with text and label columns."
        )

    else:

        prediction = model.predict([news])[0]

        probabilities = model.predict_proba([news])[0]

        confidence = max(probabilities) * 100

        st.subheader("Analysis Result")

        if prediction == "FAKE":

            st.error("⚠️ Model prediction: Potentially Fake News")

        elif prediction == "REAL":

            st.success("✅ Model prediction: Real News")

        else:

            st.warning(f"Model prediction: {prediction}")

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

        st.info(
            "This is a text-classification prediction, "
            "not proof that the article is true or false. "
            "Verify important claims using reliable sources."
        )

st.divider()

st.header("📊 About the System")

col1, col2, col3 = st.columns(3)

col1.metric("Technology", "Machine Learning")

col2.metric("Algorithm", "Logistic Regression")

col3.metric("Text Analysis", "TF-IDF")