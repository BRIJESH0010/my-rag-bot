import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import os
from dotenv import load_dotenv

# Load the variables from the .env file
load_dotenv()

# Get the key from the environment variable
api_key = os.getenv("GEMINI_API_KEY")

# Configure using that variable
genai.configure(api_key=api_key)

# ... rest of your code ...
# -------------------------
# CONFIG
# -------------------------

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
genai.configure(api_key="AIzaSyBo1sLrTIOMCYu5r1U-KQZk97cJVDAhBhE")
model = genai.GenerativeModel("gemini-3-flash-preview") # Stable model use karein
# -------------------------
# PDF LOADING FUNCTION
# -------------------------
pdfpath = input("Enter File Path : ").strip().replace('"', '')

loader=PyPDFLoader(pdfpath)
docs = loader.load()
# -------------------------
# TEXT SPLITTING (IMPORTANT)
# -------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,      # size of each chunk
    chunk_overlap=100    # overlap between chunks
)

chunks = splitter.split_documents(docs)

# Extract only text
documents = [doc.page_content for doc in chunks]

print(f"Total chunks created: {len(documents)}")

# -------------------------
# CREATE EMBEDDINGS
# -------------------------
doc_embeddings = embed_model.encode(documents)
doc_embeddings = np.array(doc_embeddings).astype("float32")

# ✅ Normalize
faiss.normalize_L2(doc_embeddings)

# -------------------------
# FAISS INDEX
# -------------------------
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(doc_embeddings)

# -------------------------
# QUERY FUNCTION
# -------------------------
def ask_question(query):
    query_vector = embed_model.encode([query]).astype("float32")
    faiss.normalize_L2(query_vector)

    distances, indices = index.search(query_vector, k=5)

    retrieved_docs = [documents[i] for i in indices[0]]
    context = "\n\n".join(retrieved_docs)

    prompt = f"""
Answer ONLY using the context below.
If not found, say "I don't know".

Context:
{context}

Question:
{query}
"""

    response = model.generate_content(prompt)
    return response.text

# -------------------------
# RUN
print("🔥 RAG Ready with Text Splitter!")

while True:
    q = input("\nAsk (type 'exit'): ")
    if q.lower() == "exit":
        break

    print("-" * 40)
    print(ask_question(q))



