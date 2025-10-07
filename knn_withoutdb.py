from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model =SentenceTransformer('all-MiniLM-L6-v2')

docs =[
    "AI helps doctors",
    "Machine learning in finance",
    "Deep learning improves vision",
    "AI in medical imaging",
    "Financial risk modeling"
]

doc_embeddings = model.encode(docs)

# Query
query = "AI in medicine"
query_emb = model.encode([query])[0]

# Compute similarities
sims = [cosine_similarity([query_emb], [doc])[0][0] for doc in doc_embeddings]

# Find nearest neighbor
nearest_idx = np.argmax(sims)
print("Query:", query)
print("Most similar document:", docs[nearest_idx])
print("Similarity score:", sims[nearest_idx])