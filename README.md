# RAG Pipeline with Hybrid Search

Retrieval-augmented generation over company documents, built the way
enterprise GenAI teams do it: hybrid retrieval, then grounded answers
with citations.

## How it works
1. **Chunk** documents into overlapping 60-word passages.
2. **Index twice** – BM25 for exact keyword matches (policy names, numbers)
   and TF-IDF cosine for semantic similarity.
3. **Fuse** both rankings with reciprocal rank fusion, so a chunk ranked
   highly by either method surfaces.
4. **Answer** – Gemini writes the answer from retrieved chunks only and
   cites source doc ids; without an API key the top chunk is returned
   extractively, keeping the pipeline demoable offline.

## Run
```bash
python rag.py "how many days can I work from home?"
GEMINI_API_KEY=your_key python rag.py "what is the hotel limit?"
pytest -q
```

## Why hybrid
Keyword search alone misses paraphrases ("work from home" vs "remote
work"); semantic search alone misses exact terms and figures. Fusion gets
both, which is why production RAG systems use it.
