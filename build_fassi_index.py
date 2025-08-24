# build_faiss_index.py
import os
import json
import numpy as np
import faiss
import gspread
from dotenv import load_dotenv
import google.generativeai as genai

# -------------------------
# env & clients
# -------------------------
load_dotenv()
SPREADSHEET_ID = os.getenv("SPREADSHEET_ID")
CREDS_FILE     = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

assert SPREADSHEET_ID, "SPREADSHEET_ID missing in .env"
assert CREDS_FILE, "GOOGLE_APPLICATION_CREDENTIALS missing in .env"
assert GEMINI_API_KEY, "GEMINI_API_KEY missing in .env"

genai.configure(api_key=GEMINI_API_KEY)
gc = gspread.service_account(filename=CREDS_FILE)
sh = gc.open_by_key(SPREADSHEET_ID)
ws = sh.sheet1  # uses your first tab ("RAG_Live_Data" per your sheet)

# -------------------------
# helpers
# -------------------------
EMBED_MODEL = "text-embedding-004"  # Gemini embeddings

def embed_texts(texts):
    """Return np.ndarray (n, d) of embeddings using Gemini only."""
    # google-generativeai supports batch via list input
    # Fallback: chunk if very large
    out = []
    for t in texts:
        emb = genai.embed_content(model=EMBED_MODEL, content=t)["embedding"]
        out.append(emb)
    return np.asarray(out, dtype="float32")

def fetch_docs():
    """Get rows from sheet and build (doc_id, text, meta)."""
    rows = ws.get_all_records()
    docs = []
    for r in rows:
        # build a clean text field to embed (title + body are most useful)
        text = f"Title: {r['title']}\nBody: {r['body']}\nSource: {r['source']}\nUpdated: {r['updated_at']}"
        meta = {
            "doc_id": r["doc_id"],
            "title": r["title"],
            "body": r["body"],
            "source": r["source"],
            "updated_at": r["updated_at"],
        }
        docs.append((r["doc_id"], text, meta))
    return docs

# -------------------------
# build index (initial)
# -------------------------
def build_index():
    docs = fetch_docs()
    if not docs:
        print("No rows found in the sheet.")
        return None, []

    texts = [t for _, t, _ in docs]
    embs = embed_texts(texts)            # shape (N, d)
    dim = embs.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embs)                      # add all vectors

    # store metadata in the same order FAISS received vectors
    metas = [m for _, _, m in docs]

    print(f"✅ Indexed {len(metas)} rows. Embedding dim = {dim}.")
    return index, metas

# -------------------------
# search
# -------------------------
def search(index, metas, query, k=3):
    q_emb = embed_texts([query])  # (1, d)
    D, I = index.search(q_emb, k) # distances & indices
    hits = []
    for rank, (idx, dist) in enumerate(zip(I[0], D[0]), start=1):
        if 0 <= idx < len(metas):
            m = metas[idx]
            hits.append({
                "rank": rank,
                "score_l2": float(dist),
                "doc_id": m["doc_id"],
                "title": m["title"],
                "body": m["body"],
                "source": m["source"],
                "updated_at": m["updated_at"],
            })
    return hits

if __name__ == "__main__":
    index, metas = build_index()
    if index is not None:
        # quick retrieval test
        test_query = "Which product has good battery life?"
        results = search(index, metas, test_query, k=1)
        print(f"\n🔎 Query: {test_query}\nTop matches:")
        for r in results:
            print(f"- #{r['rank']} (L2={r['score_l2']:.3f}) | doc_id={r['doc_id']} | {r['title']} | {r['updated_at']}")
