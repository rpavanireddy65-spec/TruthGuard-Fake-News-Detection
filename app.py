import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import Pipeline

from sklearn.metrics import accuracy_score, classification_report


# Load dataset
data = pd.read_csv("news.csv")

# Expected columns:
# text, label
# label: REAL or FAKE

data = data.dropna(subset=["text", "label"])

X = data["text"].astype(str)

y = data["label"].astype(str).str.upper()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create AI model
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=10000
    )),
    ("classifier", LogisticRegression(
        max_iter=1000
    ))
])

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("Model Accuracy:",
      accuracy_score(y_test, predictions))

print(classification_report(y_test, predictions))


# News detection function
def detect_news(news):

    prediction = model.predict([news])[0]

    probabilities = model.predict_proba([news])[0]

    confidence = max(probabilities) * 100

    print("\nNews Analysis Result")

    print("Prediction:", prediction)

    print("Model Confidence:", round(confidence, 2), "%")


# User input
news = input("\nEnter News Article: ")

detect_news(news)