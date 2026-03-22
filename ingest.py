import os
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

index = pc.Index("rag-demo")

def chunk_by_paragraph(text):
    return [p.strip() for p in text.split("\n") if p.strip()]

def embed(text):
    return client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    ).data[0].embedding

with open("data/sample.txt", "r") as f:
    text = f.read()

documents = chunk_by_paragraph(text)

vectors = []

for i, doc in enumerate(documents):
    vectors.append({
        "id": str(i),
        "values": embed(doc),
        "metadata": {"text": doc}
    })

if index.describe_index_stats()["total_vector_count"] == 0:
    index.upsert(vectors=vectors)
    print("Data successfully indexed.")
else:
    print("Index already contains data. Skipping ingestion.")