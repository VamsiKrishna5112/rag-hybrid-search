"""RAG pipeline with hybrid search: BM25 keyword + TF-IDF semantic, fused.

Chunks documents, indexes them two ways, retrieves with reciprocal rank
fusion, and answers with citations to the source chunks. An LLM (Gemini,
when GEMINI_API_KEY is set) writes the final answer from retrieved chunks;
without a key it returns the top chunk extractively, so the retrieval
pipeline is fully demoable offline.
"""
import math, os, re
from collections import Counter

def tokenise(text): return re.findall(r"[a-z0-9]+", text.lower())

def chunk(text, size=60, overlap=15):
    words = text.split()
    return [" ".join(words[i:i+size]) for i in range(0, max(len(words)-overlap, 1), size-overlap)] or [text]

class HybridIndex:
    def __init__(self, docs):
        self.chunks = []  # (doc_id, text)
        for doc_id, text in docs.items():
            for c in chunk(text): self.chunks.append((doc_id, c))
        self.tokens = [tokenise(c) for _, c in self.chunks]
        self.avg_len = sum(len(t) for t in self.tokens) / max(len(self.tokens), 1)
        df = Counter()
        for t in self.tokens: df.update(set(t))
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def bm25(self, query, k1=1.5, b=0.75):
        scores = []
        for toks in self.tokens:
            tf = Counter(toks); s = 0.0
            for w in tokenise(query):
                if w in tf:
                    s += self.idf.get(w, 0) * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(toks) / self.avg_len))
            scores.append(s)
        return scores

    def tfidf_cosine(self, query):
        q = Counter(tokenise(query))
        qv = {w: c * self.idf.get(w, 0) for w, c in q.items()}
        qn = math.sqrt(sum(v*v for v in qv.values())) or 1.0
        scores = []
        for toks in self.tokens:
            tf = Counter(toks)
            dot = sum(qv[w] * tf.get(w, 0) * self.idf.get(w, 0) for w in qv)
            dn = math.sqrt(sum((c * self.idf.get(w, 0))**2 for w, c in tf.items())) or 1.0
            scores.append(dot / (qn * dn))
        return scores

    def search(self, query, top_k=3):
        """Reciprocal rank fusion of BM25 and TF-IDF rankings."""
        fused = [0.0] * len(self.chunks)
        for scores in (self.bm25(query), self.tfidf_cosine(query)):
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            for rank, i in enumerate(order):
                if scores[i] > 0: fused[i] += 1.0 / (60 + rank)
        best = sorted(range(len(fused)), key=lambda i: -fused[i])[:top_k]
        return [{"doc": self.chunks[i][0], "chunk": self.chunks[i][1], "score": round(fused[i], 4)}
                for i in best if fused[i] > 0]

def answer(index, query):
    hits = index.search(query)
    if not hits: return {"answer": "No relevant document found.", "sources": []}
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        import json, urllib.request
        ctx = "\n\n".join(f"[{h['doc']}] {h['chunk']}" for h in hits)
        prompt = f"Answer using only these sources, cite doc ids:\n{ctx}\n\nQuestion: {query}"
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={key}",
            data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            text = json.load(r)["candidates"][0]["content"]["parts"][0]["text"]
    else:
        text = hits[0]["chunk"]
    return {"answer": text, "sources": [h["doc"] for h in hits]}

DEMO_DOCS = {
    "leave-policy": "Employees get 24 days of paid leave per year. Leave must be applied 7 days in advance through the HR portal. Unused leave up to 10 days can be carried forward to the next year.",
    "remote-work": "Employees may work remotely up to 3 days a week with manager approval. A home office allowance of 15000 rupees is provided once. Core hours are 11am to 4pm IST for team meetings.",
    "expense-policy": "Travel expenses are reimbursed within 15 working days. Hotel limit is 6000 rupees per night in metro cities. Receipts must be uploaded to the expense portal within 30 days.",
}

if __name__ == "__main__":
    import sys
    idx = HybridIndex(DEMO_DOCS)
    q = " ".join(sys.argv[1:]) or "how many days can I work from home?"
    print(answer(idx, q))
