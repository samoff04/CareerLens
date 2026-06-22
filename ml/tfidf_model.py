from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle

def train_tfidf(df):
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df["description"])

    pickle.dump(vectorizer, open("artifacts/tfidf_vectorizer.pkl", "wb"))
    pickle.dump(tfidf_matrix, open("artifacts/tfidf_matrix.pkl", "wb"))

    return vectorizer, tfidf_matrix