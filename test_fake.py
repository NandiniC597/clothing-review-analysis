import pickle

# Load saved model and vectorizer
model = pickle.load(open("fake_model.pkl", "rb"))
vectorizer = pickle.load(open("fake_vectorizer.pkl", "rb"))

print("Fake Review Detection System")
print("Type 'exit' to quit\n")

while True:
    review = input("Enter Review: ")

    if review.lower() == "exit":
        break

    # Convert review to TF-IDF features
    review_vector = vectorizer.transform([review])

    # Predict
    prediction = model.predict(review_vector)[0]

    # Probability
    probability = model.predict_proba(review_vector).max() * 100

    print("\nResult:")
    if prediction == "deceptive":
        print("Review Type : Fake Review")
    else:
        print("Review Type : Real Review")

    print(f"Confidence  : {probability:.2f}%")
    print("-" * 40)