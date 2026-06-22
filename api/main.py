from fastapi import FastAPI
import pandas as pd
import pickle

from ml.hybrid import recommend

app = FastAPI()

df = pd.read_pickle("artifacts/jobs.pkl")

tfidf_vectorizer = pickle.load(open("artifacts/tfidf_vectorizer.pkl", "rb"))
tfidf_matrix = pickle.load(open("artifacts/tfidf_matrix.pkl", "rb"))
embeddings = pickle.load(open("artifacts/job_embeddings.pkl", "rb"))

@app.get("/")
def home():
    return {"status": "JobMatch AI running"}

@app.get("/recommend")
def get_recommendations(query: str):
    return {
        "results": recommend(query, df, tfidf_vectorizer, tfidf_matrix, embeddings)
    }