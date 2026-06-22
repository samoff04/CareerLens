from sentence_transformers import SentenceTransformer
import pickle

model = SentenceTransformer("all-MiniLM-L6-v2")

def get_embeddings(df):
    embeddings = model.encode(df["description"].tolist())
    pickle.dump(embeddings, open("artifacts/job_embeddings.pkl", "wb"))
    return embeddings