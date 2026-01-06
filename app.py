import streamlit as st
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI

st.set_page_config(page_title="Construction RAG Assistant", layout="wide")

OPENROUTER_API_KEY = st.secrets["OPENROUTER_API_KEY"]

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("faiss_index/index.faiss")
with open("faiss_index/metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

def retrieve_chunks(query, k=4):
    query_emb = model.encode([query]).astype("float32")
    distances, indices = index.search(query_emb, k)
    return [metadata[i] for i in indices[0]]

def generate_answer(context, question):
    prompt = f"""
You are an AI assistant for a construction marketplace.

Answer ONLY using the provided context.
If the answer is not in the context, say:
"Answer not found in the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""
    response = client.chat.completions.create(
        model="mistralai/mistral-7b-instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response.choices[0].message.content

st.title("Construction Marketplace RAG Assistant")

query = st.text_input("Ask a question based on internal documents:")

if query:
    retrieved = retrieve_chunks(query)

    st.subheader("🔍 Retrieved Context")
    context_text = ""
    for i, chunk in enumerate(retrieved):
        st.markdown(f"**Chunk {i+1} (Source: {chunk['source']})**")
        st.write(chunk["text"])
        context_text += chunk["text"] + "\n\n"

    st.subheader("✨ Final Answer")
    answer = generate_answer(context_text, query)
    st.success(answer)
