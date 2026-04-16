\# PDF-Based RAG Chatbot using FAISS \& Gemini AI



A powerful Retrieval-Augmented Generation (RAG) system that allows users to interact with PDF documents. This project uses semantic search to find relevant context from documents and generates accurate answers using Google's Gemini Pro model.



\## 🚀 Overview

This application processes PDF files by breaking them into manageable text chunks, converting those chunks into high-dimensional vector embeddings, and storing them in a FAISS index for efficient similarity searches. When a user asks a question, the system retrieves the most relevant snippets and uses Gemini AI to provide a concise answer.



\## ✨ Key Features

\* \*\*Document Processing:\*\* Efficiently loads and parses PDF files using `PyPDFLoader`.

\* \*\*Smart Text Splitting:\*\* Utilizes `RecursiveCharacterTextSplitter` to maintain context across chunks.

\* \*\*Vector Embeddings:\*\* Uses `all-MiniLM-L6-v2` from Sentence Transformers for accurate semantic representation.

\* \*\*Fast Retrieval:\*\* Leverages `FAISS` (Facebook AI Similarity Search) for lightning-fast document searching.

\* \*\*Generative AI:\*\* Integrated with `Gemini-1.5-Flash` for natural language response generation.



\## 🛠️ Tech Stack

\* \*\*Language:\*\* Python

\* \*\*AI Models:\*\* Google Gemini, Sentence-Transformers

\* \*\*Vector DB:\*\* FAISS

\* \*\*Frameworks:\*\* LangChain, NumPy



\## ⚙️ Installation \& Setup



1\. \*\*Clone the repository:\*\*

&#x20;  ```bash

&#x20;  git clone \[https://github.com/YOUR\_USERNAME/YOUR\_REPO\_NAME.git](https://github.com/YOUR\_USERNAME/YOUR\_REPO\_NAME.git)

&#x20;  cd YOUR\_REPO\_NAME

