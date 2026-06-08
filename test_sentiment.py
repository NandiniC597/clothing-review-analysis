import pickle

model = pickle.load(
    open("sentiment_model.pkl", "rb")
)

vectorizer = pickle.load(
    open("sentiment_vectorizer.pkl", "rb")
)

while True:

    review = input("Enter Review: ")

    if review.lower() == "exit":
        break

    review_vector = vectorizer.transform([review])

    prediction = model.predict(
        review_vector
    )[0]

    print("\nSentiment:", prediction)