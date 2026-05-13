import os
import fitz  # PyMuPDF
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from config import DATA_DIR, CHROMA_DB_DIR, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL_NAME

def clean_text(text: str) -> str:
    # Preserve single newlines for lists, but collapse excessive ones
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove multiple spaces but keep horizontal tabs or single spaces
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

def process_pdfs():
    if not os.path.exists(DATA_DIR):
        print(f"Data directory {DATA_DIR} does not exist.")
        return 0

    pdf_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    
    if not pdf_files:
        print("No PDF files found in the data directory.")
        return 0

    documents = []
    metadata = []
    ids = []

    print(f"Found {len(pdf_files)} PDF files. Extracting text...")
    
    for pdf_file in pdf_files:
        pdf_path = os.path.join(DATA_DIR, pdf_file)
        try:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text("text")
                cleaned_text = clean_text(text)
                
                if len(cleaned_text) > 50: # Skip empty or near-empty pages
                    documents.append(cleaned_text)
                    metadata.append({"source": pdf_file, "page": page_num + 1})
        except Exception as e:
            print(f"Error processing {pdf_file}: {e}")

    if not documents:
        print("No valid text extracted from PDFs.")
        return 0

    print("Chunking text...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", "?", "!", " ", ""]
    )

    chunked_docs = []
    chunked_metadata = []
    chunked_ids = []

    chunk_counter = 0
    for doc, meta in zip(documents, metadata):
        chunks = text_splitter.split_text(doc)
        for i, chunk in enumerate(chunks):
            chunked_docs.append(chunk)
            chunked_metadata.append(meta)
            chunked_ids.append(f"{meta['source']}_page{meta['page']}_chunk{i}")
            chunk_counter += 1

    print(f"Created {chunk_counter} chunks. Generating embeddings and storing in ChromaDB...")
    
    # Initialize embedding model
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    
    # Generate embeddings
    embeddings = embedding_model.encode(chunked_docs, show_progress_bar=True).tolist()

    # Initialize ChromaDB client with persistent storage
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    
    # Create or get collection
    collection = chroma_client.get_or_create_collection(name="pdf_knowledge_base", metadata={"hnsw:space": "l2"})

    # Delete existing documents to prevent duplicates on re-index (simple approach)
    # In a production app, we would selectively update based on file hashes.
    try:
        collection.delete(where={"source": {"$in": pdf_files}})
    except Exception:
        pass # Ignore if collection is empty

    # Add new chunks in batches
    batch_size = 500
    for i in range(0, len(chunked_docs), batch_size):
        end_idx = min(i + batch_size, len(chunked_docs))
        collection.add(
            documents=chunked_docs[i:end_idx],
            embeddings=embeddings[i:end_idx],
            metadatas=chunked_metadata[i:end_idx],
            ids=chunked_ids[i:end_idx]
        )

    print("Ingestion complete!")
    return chunk_counter

if __name__ == "__main__":
    process_pdfs()
