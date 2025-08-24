# rag_faiss_chat_auto_sync.py
import os
import time
import threading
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

genai.configure(api_key=GEMINI_API_KEY)
gc = gspread.service_account(filename=CREDS_FILE)
sh = gc.open_by_key(SPREADSHEET_ID)
ws = sh.sheet1  # RAG_Live_Data tab

# -------------------------
# helpers
# -------------------------
EMBED_MODEL = "text-embedding-004"

def embed_texts(texts):
    out = []
    for t in texts:
        emb = genai.embed_content(model=EMBED_MODEL, content=t)["embedding"]
        out.append(emb)
    return np.asarray(out, dtype="float32")

def fetch_docs():
    rows = ws.get_all_records()
    docs = []
    for r in rows:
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
# index manager
# -------------------------
class SheetIndex:
    def __init__(self):
        self.index = None
        self.metas = []
        self.doc_ids = set()
        self.lock = threading.Lock()  # thread-safe updates

    def build_initial(self):
        docs = fetch_docs()
        if not docs:
            print("No data in sheet yet.")
            return
        texts = [t for _, t, _ in docs]
        embs = embed_texts(texts)
        dim = embs.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embs)
        self.metas.extend([m for _, _, m in docs])
        self.doc_ids.update([d for d, _, _ in docs])
        print(f"✅ Index built with {len(self.metas)} rows.")

    def sync_new_rows(self):
        docs = fetch_docs()
        new_docs = [d for d in docs if d[0] not in self.doc_ids]
        if not new_docs:
            return 0
        texts = [t for _, t, _ in new_docs]
        embs = embed_texts(texts)
        with self.lock:
            self.index.add(embs)
            self.metas.extend([m for _, _, m in new_docs])
            self.doc_ids.update([d for d, _, _ in new_docs])
        print(f"🔄 Synced {len(new_docs)} new rows.")
        return len(new_docs)

    def search(self, query, k=3):
        # On-demand sync before search
        self.sync_new_rows()
        q_emb = embed_texts([query])
        D, I = self.index.search(q_emb, k)
        results = []
        for rank, (idx, dist) in enumerate(zip(I[0], D[0]), start=1):
            if 0 <= idx < len(self.metas):
                m = self.metas[idx]
                results.append(m)
        return results

# -------------------------
# background auto-sync
# -------------------------
def start_auto_sync(sheet_index, interval_sec=300):
    def sync_loop():
        while True:
            time.sleep(interval_sec)
            try:
                print("\n⏱️ Running auto-sync...")
                sheet_index.sync_new_rows()
            except Exception as e:
                print("Auto-sync error:", e)
    t = threading.Thread(target=sync_loop, daemon=True)
    t.start()

# -------------------------
# Q&A chatbot
# -------------------------
def chat_loop():
    si = SheetIndex()
    si.build_initial()

    # start auto sync every 5 minutes (300 sec)
    start_auto_sync(si, interval_sec=30)

    while True:
        query = input("\n❓ Ask me something (or type 'exit'): ").strip()
        if query.lower() in ["exit", "quit"]:
            break

        docs = si.search(query, k=1)

        # build context for Gemini
        # Only include product title and body, no Doc IDs
        context = "\n\n".join([f"{d['title']}: {d['body']}" for d in docs])


        prompt = f"""
        You are a helpful assistant.
        Use the following product review documents to answer the user's question.

        Context:
        {context}

        Question: {query}

        Answer clearly and naturally in a conversational style.
        Do NOT mention document IDs or sources. Just answer interactively and refer to products by their names only.
        """


        response = genai.GenerativeModel("gemini-1.5-flash").generate_content(prompt)
        print("\n🤖 Answer:", response.text)

# -------------------------
# run
# -------------------------
if __name__ == "__main__":
    chat_loop()
