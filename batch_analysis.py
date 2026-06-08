import pandas as pd
import pickle

# Load Models

fake_model = pickle.load(
    open("fake_model.pkl", "rb")
)

fake_vectorizer = pickle.load(
    open("fake_vectorizer.pkl", "rb")
)

sentiment_model = pickle.load(
    open("sentiment_model.pkl", "rb")
)

sentiment_vectorizer = pickle.load(
    open("sentiment_vectorizer.pkl", "rb")
)

# Load Reviews

df = pd.read_csv("product_reviews.csv")

reviews = df["Review"]

fake_results = []
sentiment_results = []

for review in reviews:

    # Fake Detection

    fake_vec = fake_vectorizer.transform([review])

    fake_pred = fake_model.predict(fake_vec)[0]

    if fake_pred == "deceptive":
        fake_results.append("Fake")
    else:
        fake_results.append("Real")

    # Sentiment

    sent_vec = sentiment_vectorizer.transform([review])

    sent_pred = sentiment_model.predict(sent_vec)[0]

    sentiment_results.append(sent_pred)

df["Fake_Status"] = fake_results

df["Sentiment"] = sentiment_results

df.to_csv(
    "analysis_results.csv",
    index=False
)

print(df.head())

print("\nSaved: analysis_results.csv")