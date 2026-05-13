import json
import httpx
import chromadb
from sentence_transformers import SentenceTransformer
from config import CHROMA_DB_DIR, EMBEDDING_MODEL_NAME, OLLAMA_BASE_URL, LLM_MODEL, SIMILARITY_THRESHOLD, TOP_K

# Initialize resources globally to load them only once into memory
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)

def get_collection():
    try:
        return chroma_client.get_collection(name="pdf_knowledge_base")
    except Exception:
        return None

def retrieve_context(query: str):
    collection = get_collection()
    if not collection:
        return None, []
        
    query_embedding = embedding_model.encode(query).tolist()
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K
    )
    
    if not results['documents'] or not results['documents'][0]:
        return None, []

    # Check distances
    distances = results['distances'][0]
    valid_docs = []
    valid_metas = []
    
    for i, dist in enumerate(distances):
        if dist <= SIMILARITY_THRESHOLD:
            valid_docs.append(results['documents'][0][i])
            valid_metas.append(results['metadatas'][0][i])

    if not valid_docs:
        return None, []
        
    context = "\n\n".join(valid_docs)
    return context, valid_metas

async def rewrite_query(query: str, history: list[dict]):
    if not history:
        return query
        
    # Build a small prompt for Ollama to condense the conversation
    history_text = "\n".join([f"{m['role']}: {m['content']}" for m in history[-3:]]) # Just last 3 turns
    
    rewrite_prompt = f"""Given the following conversation history and a follow-up question, rewrite the follow-up question to be a standalone search query that includes all necessary context (like scheme names or topics mentioned previously).
    
Conversation History:
{history_text}

Follow-up Question: {query}
Standalone Search Query:"""

    payload = {
        "model": LLM_MODEL,
        "prompt": rewrite_prompt,
        "stream": False,
        "options": {"temperature": 0.0}
    }
    
    try:
        async with httpx.AsyncClient() as client:
            res = await client.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=30.0)
            if res.status_code == 200:
                data = res.json()
                rewritten = data.get("response", "").strip()
                if rewritten:
                    return rewritten
    except Exception:
        pass
    
    return query

async def stream_rag_response(query: str, history: list[dict] = []):
    # Step 1: Rewrite the query based on conversation history
    search_query = await rewrite_query(query, history)
    print(f"--- DEBUG: Original Query: {query}")
    print(f"--- DEBUG: Search Query: {search_query}")
    
    # Step 2: Retrieve context using the REWRITTEN query
    context, sources = retrieve_context(search_query)
    print(f"--- DEBUG: Context retrieved? {'Yes' if context else 'No'} (Length: {len(context) if context else 0})")
    
    if not context:
        yield json.dumps({"token": "Information not available in provided documents.", "sources": []}) + "\n"
        return

    prompt = f"""<Context>
{context}
</Context>

<Question>
{query}
</Question>

You are an expert government assistant for the Startup India initiative. Your goal is to provide accurate, detailed, and helpful information based ONLY on the provided Context.

Rules:
1. Answer the question comprehensively using the provided Context. 
2. If the Context contains lists, tables, or multiple points, include ALL relevant items in your answer.
3. Use a professional and clear tone. Use Markdown for formatting (bolding, lists, etc.).
4. CRITICAL: If the Context DOES NOT contain the specific information needed to answer the question, respond with: "Information not available in provided documents." 
5. Do not make up information or use outside knowledge.
6. Preserve and format any URLs found in the Context as Markdown links.

Answer:"""

    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": 0.1 # Keep it deterministic for RAG
        }
    }

    # Format and deduplicate sources
    source_data = [{"source": s.get("source", "Unknown"), "page": s.get("page", "Unknown")} for s in sources]
    unique_sources = [dict(t) for t in {tuple(d.items()) for d in source_data}]
    
    # Send the sources first
    yield json.dumps({"token": "", "sources": unique_sources}) + "\n"

    # Stream the Ollama response
    async with httpx.AsyncClient() as client:
        try:
            async with client.stream("POST", f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=120.0) as response:
                if response.status_code != 200:
                    yield json.dumps({"token": f"\n[Error from LLM: {response.status_code}]", "sources": []}) + "\n"
                    return
                
                async for line in response.aiter_lines():
                    if line:
                        try:
                            data = json.loads(line)
                            if "response" in data:
                                yield json.dumps({"token": data["response"], "sources": []}) + "\n"
                        except json.JSONDecodeError:
                            pass
        except Exception as e:
            yield json.dumps({"token": f"\n[Backend Connection Error: {str(e)}]", "sources": []}) + "\n"
