import os
import logging
from Documents import documents
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import Client
from IPython.display import Markdown
from embeddingDB import GeminiEmbeddingFunction
import chromadb


# Load environment variables from .env file
# Searches for .env in the current directory and loads them
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
DB_NAME = os.getenv("DB_NAME")

client = genai.Client(api_key=GOOGLE_API_KEY)

embed_fn = GeminiEmbeddingFunction(input_client=client)
embed_fn.document_mode = True

chroma_client = chromadb.Client()
db = chroma_client.get_or_create_collection(name=DB_NAME, embedding_function=embed_fn)

db.add(documents=documents, ids=[str(i) for i in range(len(documents))])

print(f"Number of documents in the database: {db.count()}")

# Switch to query mode when generating embeddings.
embed_fn.document_mode = False

while True:
    # Search the Chroma DB using the specified query.
    query = input("Enter your question: ")

    if not query.strip():
        print("No query provided. Exiting.")
        exit()
    query_oneline = query.replace("\n", " ")

    result = db.query(query_texts=[query], n_results=2)
    [all_passages] = result["documents"]

    print(f"Found {len(all_passages)} results:\n")

    for i, passage in enumerate(all_passages):
        print(f"--- Result {i+1} ---")
        print(passage)
        print("\n") # Add distinct spacing between docs

    # This prompt is where you can specify any guidance on tone, or what topics the model should stick to, or avoid.
    prompt = f"""You are a helpful and informative bot that answers questions using text from the reference passage included below. 
    Be sure to respond in a complete sentence, being comprehensive, including all relevant background information. 
    However, you are talking to a devops engineer, so be sure to be professional amd use appropriate terminology. Also,
    strike a friendly and converstional tone. If the passage is irrelevant to the answer, you may ignore it.

    QUESTION: {query_oneline}
    """

    # Add the retrieved documents to the prompt.
    for passage in all_passages:
        passage_oneline = passage.replace("\n", " ")
        prompt += f"PASSAGE: {passage_oneline}\n"

    #print(f"The eventual primpt is {prompt}")

    answer = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt)

    print(answer.text)

