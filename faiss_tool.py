from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Your documents
docs = [
    "sun is very hungry",
    "mohit is very happy",
    "deepak is very sad",
    "AI is very useful in medical",
    "AI has some disadvantages also",
    "mysure is good city",
    "mysuru is beautiful",
]

# Generate embeddings
doc_embeddings = model.encode(docs).astype('float32')  # FAISS needs float32

# Build FAISS index
dim = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dim)  # L2 = Euclidean distance
index.add(doc_embeddings)       # add vectors to index

# Query
query = "mysuru very beautiful"
query_emb = model.encode([query])[0].astype('float32')

# Search for nearest neighbor
D, I = index.search(np.array([query_emb]), k=1)  # k=1 → top 1 neighbor

print("Query:", query)
print("Most similar document:", docs[I[0][0]])
print("Distance:", D[0][0])
