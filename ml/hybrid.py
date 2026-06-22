import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

def recommend(query, df, tfidf_vectorizer, tfidf_matrix, embeddings, top_k=5):

    q_tfidf = tfidf_vectorizer.transform([query])
    tfidf_scores = cosine_similarity(q_tfidf, tfidf_matrix).flatten()

    q_emb = model.encode([query])
    bert_scores = cosine_similarity(q_emb, embeddings).flatten()

    final_scores = 0.4 * tfidf_scores + 0.6 * bert_scores

    top_idx = np.argsort(final_scores)[::-1][:top_k]

    results = []
    for i in top_idx:
        results.append({
            "title": df.iloc[i]["title"],
            "company": df.iloc[i]["company"],
            "score": float(final_scores[i])
        })

    return results