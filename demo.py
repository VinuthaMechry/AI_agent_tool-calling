import os

import os
from openai import AzureOpenAI

client = AzureOpenAI(
    api_version="2024-12-01-preview",
    azure_endpoint="https://cds-ds-openai-001-x.openai.azure.com/",
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
)


import os
import pdfplumber
import pytesseract
from PIL import Image

import os


from bs4 import BeautifulSoup

def load_html(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f, "lxml")

    # Remove scripts & styles
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    return "\n".join(lines)


def load_pdf(path: str) -> str:
    import pdfplumber
    import pytesseract

    text = ""

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()

            if page_text and page_text.strip():
                text += page_text + "\n"
            else:
                image = page.to_image(resolution=300).original
                text += pytesseract.image_to_string(image) + "\n"

    return text

def load_file(path: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    path = path.lower()

    if path.endswith(".pdf"):
        return load_pdf(path)

    elif path.endswith(".txt"):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    elif path.endswith(".html") or path.endswith(".htm"):
        return load_html(path)

    else:
        raise ValueError("Unsupported file type. Use PDF, TXT, or HTML.")



 # preview extracted text



def clean_text(text: str) -> str:
    return (
        text.replace("\x00", "")
            .replace("�", "")
            .strip()
    )
import tiktoken

def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 100,
    model: str = "text-embedding-3-small",
):
    encoding = tiktoken.encoding_for_model(model)
    tokens = encoding.encode(text)

    chunks = []
    start = 0

    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text = encoding.decode(chunk_tokens)
        chunks.append(chunk_text)
        start += chunk_size - overlap

    return chunks



import numpy as np

def embed_texts(texts: list[str]) -> np.ndarray:
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    embeddings = [item.embedding for item in response.data]
    return np.array(embeddings, dtype="float32")



import faiss

import faiss
import pickle
import os
import numpy as np

class FaissIndex:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatL2(dim)
        self.documents = []

    def add(self, embeddings: np.ndarray, docs: list[str]):
        self.index.add(embeddings)
        self.documents.extend(docs)

    def search(self, query_embedding: np.ndarray, k: int = 5):
        distances, indices = self.index.search(query_embedding, k)
        return [self.documents[i] for i in indices[0] if i < len(self.documents)]

    # ✅ SAVE
    def save(self, path: str):
        os.makedirs(path, exist_ok=True)

        faiss.write_index(self.index, os.path.join(path, "faiss.index"))

        with open(os.path.join(path, "documents.pkl"), "wb") as f:
            pickle.dump(self.documents, f)

    # ✅ LOAD
    @staticmethod
    def load(path: str):
        index = faiss.read_index(os.path.join(path, "faiss.index"))

        with open(os.path.join(path, "documents.pkl"), "rb") as f:
            documents = pickle.load(f)

        store = FaissIndex(index.d)
        store.index = index
        store.documents = documents

        return store


def build_rag_index_from_files(file_paths: list[str]):
    all_chunks = []

    for path in file_paths:
        print(f"Loading: {path}")
        text = load_file(path)

        chunks = chunk_text(text)
        print(f"  Chunks created: {len(chunks)}")

        all_chunks.extend(chunks)

    print(f"Total chunks from all files: {len(all_chunks)}")

    embeddings = embed_texts(all_chunks)
    dim = embeddings.shape[1]

    store = FaissIndex(dim)
    store.add(embeddings, all_chunks)

    return store



def retrieve(store: FaissIndex, query: str, k: int = 5) -> list[str]:
    query_embedding = embed_texts([query])
    results = store.search(query_embedding, k=k)
    return results

def generate_answer(query: str, context_chunks: list[str]) -> str:
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a helpful assistant. Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}

Answer clearly and concisely.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",  # or your Azure deployment
        messages=[
            {"role": "system", "content": "You are a helpful RAG assistant."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content

import os

def main():
    if os.path.exists("rag_store/faiss.index"):
        print("📦 Loading existing FAISS index...")
        faiss_store = FaissIndex.load("rag_store")
    else:
        print("📁 Upload files (PDF, TXT, HTML)")
        user_input = input("Files (comma separated): ")

        file_paths = [
            p.strip().strip('"')
            for p in user_input.split(",")
            if p.strip()
        ]

        faiss_store = build_rag_index_from_files(file_paths)
        faiss_store.save("rag_store")
        print("✅ Index created & saved")

    print("\n💬 Ask questions (type 'exit')")

    while True:
        query = input("❓ ")
        if query.lower() == "exit":
            break

        retrieved_chunks = retrieve(faiss_store, query, k=5)
        answer = generate_answer(query, retrieved_chunks)

        print("\n🧠 Answer:")
        print(answer)


if __name__ == "__main__":
    main()







##pip install pdfplumber pytesseract pillow
##pip install beautifulsoup4 lxml
