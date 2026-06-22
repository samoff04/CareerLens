from preprocess import load_data
from tfidf_model import train_tfidf
from bert_model import get_embeddings
import pickle

df = load_data()

vectorizer, tfidf_matrix = train_tfidf(df)
embeddings = get_embeddings(df)

df.to_pickle("artifacts/jobs.pkl")

print("Training completed")