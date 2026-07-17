import joblib
from preprocessing import clean_text
model = joblib.load("../model.pkl")
vectorizer = joblib.load("../vectorizer.pkl")

text = input("Enter message: ")

clean = clean_text(text)
x = vectorizer.transform([clean])

print("Prediction:",model.predict(x)[0])