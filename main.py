from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = ["AI in healthcare", 
             "Machine learning in finance", 
             "Deep learning improves vision"]

embeddings = model.encode(sentences)

sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]

print("Similarity:", sim)
