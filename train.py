import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from preprocessing import clean_text

df=pd.read_csv("../dataset/spam.csv")
df["clean"]=df["message"].apply(clean_text)

vectorizer=TfidfVectorizer()
x = vectorizer.fit_transform(df["clean"])
y = df["label"]

model=MultinomialNB()
model.fit(x,y)

joblib.dump(model,"../model.pkl")
joblib.dump(vectorizer,"../vectorizer.pkl")