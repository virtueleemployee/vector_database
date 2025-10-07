from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

model =SentenceTransformer('all-MiniLM-L6-V2')

docs =[
    "sun is very hungry",
    "mohit is very happy",
    "deepak is very sad",
    "AI is very usefull in medical",
    "AI has some disadvantages also",
    "mysure is good city",
    "mysuru is beautiful",
]

doc_embeddings =model.encode(docs)

query = "quantum physics and black holes"

query_embeddings =model.encode([query])[0]

#cosine similarities

sims =[cosine_similarity([query_embeddings], [docs])[0][0] for docs in doc_embeddings]

#find nearest neighbour

nearest_neighbour = np.argmax(sims)

print("query:",query)
print("most similar document:",docs[nearest_neighbour])
print("similarity score:",sims[nearest_neighbour])