import os
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

index = pc.Index("rag-demo")

def embed(text):
    return client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    ).data[0].embedding

while True:
    query = input("\nAsk a question (or type 'exit'): ")

    if query.lower() == "exit":
        break

    query_vector = embed(query)

    results = index.query(
        vector=query_vector,
        top_k=2,
        include_metadata=True
    )

    if not results["matches"]:
        print("No relevant context found.")
        continue

    print("\nRetrieved context:\n")

    context_list = []
    for match in results["matches"]:
        text = match["metadata"]["text"]
        score = match["score"]

        context_list.append(text)

        print(f"{score:.4f} | {text}")

    context = "\n".join(context_list)

    response = client.responses.create(
        model="gpt-5.4",
        input=f"""
Answer using ONLY this context.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question:
{query}
"""
    )

    print("\nAnswer:\n")
    print(response.output_text)