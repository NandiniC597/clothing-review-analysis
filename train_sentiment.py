import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
df = pd.read_csv(
    "Womens Clothing E-Commerce Reviews.csv"
)
print("Dataset Shape:", df.shape)

# Required Columns
df = df[['Review Text', 'Rating']]

df = df.dropna()

# Create Labels
def get_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

df['Sentiment'] = df['Rating'].apply(get_sentiment)

# Features
X = df['Review Text']
y = df['Sentiment']

# TF-IDF
vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X_tfidf = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Model
model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(
    y_test,
    y_pred
)

print(f"\nAccuracy: {accuracy*100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save
pickle.dump(
    model,
    open("sentiment_model.pkl", "wb")
)

pickle.dump(
    vectorizer,
    open("sentiment_vectorizer.pkl", "wb")
)

print("\nSentiment Model Saved")