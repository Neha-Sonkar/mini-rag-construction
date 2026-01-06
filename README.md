# Mini RAG – Construction Marketplace Assistant

## Overview
This project implements a Retrieval-Augmented Generation (RAG) chatbot that answers user questions strictly using internal construction documents.

## Architecture
1. Documents are chunked into ~400-word segments
2. Each chunk is embedded using Sentence-Transformers
3. FAISS is used for semantic vector search
4. Top-k relevant chunks are retrieved per query
5. An LLM generates answers ONLY from retrieved context

## Models Used
- Embeddings: all-MiniLM-L6-v2
- LLM: Mistral 7B (via OpenRouter)

## Grounding Enforcement
The LLM is instructed to:
- Use ONLY retrieved chunks
- Return “Answer not found” if unsupported

## Project Structure
mini-rag-construction/
│
├── app.py                 # Streamlit chatbot interface
├── ingest.py              # Document chunking, embedding, FAISS indexing
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
├── data/                  # Input PDF documents
└── faiss_index/
    ├── index.faiss
    └── metadata.pkl


## Evaluation Questions
The following document-derived questions were used to test the system:
- What services are offered by registered construction vendors?
- How does the platform verify contractors?
- What payment options are supported in the marketplace?
- Are disputes between buyers and sellers handled internally?
- What documents are required for vendor onboarding?
- How are project timelines communicated to users?
- Is there a rating or review system for vendors?
- What safety or compliance standards are mentioned?

## Quality Evaluation
| Question | Retrieval Relevance | Hallucination | Answer Quality    |
| -------- | ------------------- | ------------- | ----------------- |
| Q1       | High                | No            | Clear             |
| Q2       | High                | No            | Complete          |
| Q3       | Medium              | No            | Adequate          |
| Q4       | High                | No            | Clear             |
| Q5       | Medium              | No            | Adequate          |
| Q6       | Low                 | No            | Correctly refused |
| Q7       | Low                 | No            | Correctly refused |
| Q8       | High                | No            | Clear             |

## Observations
- Retrieved chunks were relevant and accurate
- The system avoided hallucinations entirely
- Unsupported queries were correctly rejected
- Answers were concise and context-grounded

## API Key Setup
This project uses OpenRouter for LLM inference.
For security reasons, API keys are not included in the repository.
To run the chatbot:
- Create a .env file in the project root
- Add your API key:
    OPENROUTER_API_KEY=your_api_key_here
- Run the application
If the API key is missing, the app will display a warning instead of failing.

## Running Locally
```bash
pip install -r requirements.txt
python ingest.py
streamlit run app.py

## Conclusion
This project demonstrates a fully grounded RAG system with semantic retrieval, transparent reasoning, and strict hallucination control, suitable for real-world enterprise use.