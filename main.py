from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline

app = FastAPI()

# Load your dataset
data = pd.read_csv("intern_data_ikarus.csv")
data.fillna("", inplace=True)

data["text"] = data["title"] + ". " + data["brand"] + ". " + data["description"] + ". " + data["material"] + ". " + data["color"]

# Load embedding model and precompute
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedding_model.encode(data["text"].tolist(), show_progress_bar=True)

# Load lightweight GenAI model
gen_model = pipeline("text-generation", model="distilgpt2")

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3

@app.post("/recommend")
def recommend_products(request: QueryRequest):
    query_embedding = embedding_model.encode([request.query])
    sims = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = sims.argsort()[-request.top_k:][::-1]

    results = []
    for idx in top_indices:
        product = data.iloc[idx]
        prompt = f"Write a creative description for: {product['title']}. {product['description']}"
        gen_text = gen_model(prompt, max_length=60, num_return_sequences=1)[0]["generated_text"]

        results.append({
            "title": product["title"],
            "brand": product["brand"],
            "price": product["price"],
            "material": product["material"],
            "color": product["color"],
            "generated_description": gen_text
        })
    
    return {"recommendations": results}
