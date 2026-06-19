# PDF RAG Chatbot using Groq & LangChain

## Project Overview

This project is a Retrieval-Augmented Generation (RAG) chatbot that answers questions from PDF documents.

The application extracts content from PDF files, converts the text into embeddings, stores them in a FAISS vector database, retrieves the most relevant information based on user queries, and generates accurate answers using a Groq-hosted LLM.

---

## Features

* PDF document ingestion
* Text chunking using Recursive Character Text Splitter
* Semantic search using vector embeddings
* FAISS vector database for retrieval
* Groq LLM integration
* Streamlit web interface
* Context-aware question answering

---

## Tech Stack

* Python
* LangChain
* Streamlit
* FAISS
* HuggingFace Embeddings
* Groq LLM
* PyPDF

---

## Architecture

PDF Documents
→ Text Extraction
→ Text Chunking
→ Embedding Generation
→ FAISS Vector Store
→ Similarity Search
→ Groq LLM
→ Response Generation

---

## Project Workflow

1. Load PDF documents from the local directory.
2. Split documents into smaller chunks.
3. Generate embeddings using HuggingFace Embeddings.
4. Store embeddings in FAISS.
5. Retrieve relevant chunks based on user queries.
6. Send retrieved context to Groq LLM.
7. Generate and display the final answer.

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```

---

## Run Application

```bash
streamlit run app.py
```

---

## Use Cases

* Educational document assistant
* Syllabus query system
* Knowledge base chatbot
* Research document search
* Enterprise document Q&A

---

## Future Enhancements

* Chat history support
* Multiple vector database support
* Hybrid search
* Source citation
* Conversation memory
* Cloud deployment

PDF Files
   ↓
Chunking
   ↓
Embeddings
   ↓
FAISS
   ↓
Retriever
   ↓
Groq LLM
   ↓
Answer











## Author

Gosangi Venkata Teja
AI Engineer | Python | GenAI | LangChain | RAG
