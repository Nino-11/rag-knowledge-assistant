# RAG Knowledge Assistant

A Retrieval-Augmented Generation (RAG) system built with OpenAI and Pinecone that answers questions using context-aware retrieval.

## Features

- Semantic search using OpenAI embeddings
- Vector database (Pinecone) for fast retrieval
- Context-grounded responses (reduces hallucination)
- Score-based retrieval inspection
- Modular ingestion + query pipeline

## Tech Stack

- Python
- OpenAI API (LLMs + embeddings)
- Pinecone (vector database)

## How It Works

1. Text data is chunked into meaningful sections
2. Each chunk is converted into embeddings
3. Embeddings are stored in Pinecone
4. User queries are embedded
5. Top relevant chunks are retrieved
6. LLM generates answer using ONLY retrieved context

## Example

**Query:**
What is RAG?

**Retrieved Context:**
0.6712 | RAG stands for Retrieval-Augmented Generation...

**Answer:**
RAG stands for Retrieval-Augmented Generation...

## Setup

```bash
pip install -r requirements.txt
````
Create `.env`:

```env
OPENAI_API_KEY=your_key
PINECONE_API_KEY=your_key
```
