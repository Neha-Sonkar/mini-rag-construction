import os
import pickle
import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
INDEX_DIR = "faiss_index"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

os.makedirs(INDEX_DIR, exist_ok=True)

def load_documents():
    docs = []
    for file in os.listdir(DATA_DIR):
        if file.endswith(".pdf"):
            reader = PdfReader(os.path.join(DATA_DIR, file))
            text = ""
            for page in reader.pages:
                text += page.extract_text()
            docs.append((file, text))
    return docs

def chunk_text(text):
    words = text.split()
    chunks = []
    for i in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):
        chunk = " ".join(words[i:i + CHUNK_SIZE])
        chunks.append(chunk)
    return chunks

docs = load_documents()

model = SentenceTransformer("all-MiniLM-L6-v2")

texts = []
metadata = []

for filename, text in docs:
    chunks = chunk_text(text)
    for chunk in chunks:
        texts.append(chunk)
        metadata.append({"source": filename, "text": chunk})

embeddings = model.encode(texts, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")

index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

faiss.write_index(index, f"{INDEX_DIR}/index.faiss")

with open(f"{INDEX_DIR}/metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)

print("✅ Documents indexed successfully")
