# local_embeddings_api.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from sentence_transformers import SentenceTransformer
import uvicorn

app = FastAPI(title="Local Embeddings API")

# Load embedding model once
model_name = "all-MiniLM-L6-v2"  # lightweight & fast; can change
model = SentenceTransformer(model_name)

class EmbedRequest(BaseModel):
    texts: List[str]

class EmbedResponse(BaseModel):
    embeddings: List[List[float]]

@app.post("/embed", response_model=EmbedResponse)
def embed_text(request: EmbedRequest):
    """
    Generate embeddings for a list of texts using local SentenceTransformer.
    """
    embeddings = model.encode(request.texts, convert_to_numpy=True).tolist()
    return {"embeddings": embeddings}


if __name__ == "__main__":
    uvicorn.run("local_embeddings_api:app", host="0.0.0.0", port=8000, reload=True)
