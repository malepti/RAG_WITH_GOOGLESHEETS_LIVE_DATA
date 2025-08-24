import streamlit as st
import os
import threading
import time
import numpy as np
import pandas as pd
import faiss
import gspread
import google.generativeai as genai
from dotenv import load_dotenv

# -------------------------
# Load environment variables
# -------------------------
load_dotenv()
SPREADSHEET_ID = os.getenv("SPREADSHEET_ID")
CREDS_FILE = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

genai.configure(api_key=GEMINI_API_KEY)
gc = gspread.service_account(filename=CREDS_FILE)
sh = gc.open_by_key(SPREADSHEET_ID)
sheet = sh.sheet1

EMBED_MODEL = "models/embedding-001"

# -------------------------
# Helpers
# -------------------------
def fetch_part_data(ws):
    rows = ws.get_all_values()
    header_row = next((i for i, row in enumerate(rows) if "Part No" in row), None)
    if header_row is None:
        return [], pd.DataFrame()
    
    raw_headers = rows[header_row]
    headers = [h.strip().replace("\n", " ") for h in raw_headers]
    data = rows[header_row + 1:]
    df = pd.DataFrame(data, columns=headers)
    
    df.columns = df.columns.str.strip().str.replace("\n", " ").str.lower()
    df = df.dropna(subset=["part no"])
    df["part no"] = df["part no"].astype(str)

    docs = []
    for _, row in df.iterrows():
        content = []
        for col in df.columns:
            try:
                value = row[col]
                if pd.notna(value) and str(value).strip() != "":
                    content.append(f"{col}: {value}")
            except Exception:
                continue
        doc_text = "\n".join(content)
        docs.append((row["part no"], doc_text))
    return docs, df

def embed_texts(texts):
    return np.array([
        genai.embed_content(model=EMBED_MODEL, content=t)["embedding"]
        for t in texts
    ]).astype("float32")

# -------------------------
# SheetIndex for FAISS
# -------------------------
class SheetIndex:
    def __init__(self):
        self.index = None
        self.df = pd.DataFrame()
        self.texts = []
        self.ids = []
        self.lock = threading.Lock()

    def rebuild_index(self):
        docs, df = fetch_part_data(sheet)
        if not docs:
            return
        texts = [t for _, t in docs]
        ids = [i for i, _ in docs]
        embs = embed_texts(texts)
        index = faiss.IndexFlatL2(embs.shape[1])
        index.add(embs)

        with self.lock:
            self.index = index
            self.texts = texts
            self.ids = ids
            self.df = df

    def search(self, query, k=3):
        self.rebuild_index()
        if not self.index or not self.texts:
            return []
        q_emb = embed_texts([query])
        D, I = self.index.search(q_emb, k)
        return [self.texts[i] for i in I[0] if i < len(self.texts)]

    def get_df(self):
        return self.df.copy()

# -------------------------
# Auto Sync Every 2 Minutes
# -------------------------
def start_auto_sync(sheet_index, interval_sec=120):
    def sync_loop():
        while True:
            time.sleep(interval_sec)
            try:
                sheet_index.rebuild_index()
                print("🔁 Synced with live data")
            except Exception as e:
                print("Auto-sync error:", e)
    threading.Thread(target=sync_loop, daemon=True).start()

# -------------------------
# Streamlit App
# -------------------------
st.set_page_config("Inventory RAG Chatbot", layout="wide")
st.title("🔧 Inventory RAG Chatbot (Live Google Sheet)")
query = st.text_input("Ask a question about inventory, parts, or stock levels:")

if "si" not in st.session_state:
    st.session_state.si = SheetIndex()
    st.session_state.si.rebuild_index()
    start_auto_sync(st.session_state.si)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar summary
with st.sidebar:
    st.header("📊 Summary")
    df = st.session_state.si.get_df()

    def get_col(possible_names):
        for col in df.columns:
            for name in possible_names:
                if name.lower() in col.lower():
                    return col
        return None

    fg_col = get_col(["fg qty"])
    critical_col = get_col(["critical stock (2xd)"])
    safety_col = get_col(["safety stock (4 x d)"])
    pr_value_col = get_col(["pr qty. value"])

    for col in [fg_col, critical_col, safety_col, pr_value_col]:
        if col:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    fg_critical_count = (df[fg_col] >= df[critical_col]).sum() if fg_col and critical_col else 0
    fg_safety_count = (df[fg_col] >= df[safety_col]).sum() if fg_col and safety_col else 0
    total_pr_value = df[pr_value_col].sum() if pr_value_col else 0

    st.markdown(f"- **Total Parts:** {len(df)}")
    st.markdown(f"- **FG Meeting Critical Stock:** {fg_critical_count}")
    st.markdown(f"- **FG Meeting Safety Stock:** {fg_safety_count}")
    st.markdown(f"- **Total PR QTY VALUE:** ₹{total_pr_value:,.0f}")

# Question → Answer
if st.button("Send") and query:
    si = st.session_state.si
    df = si.get_df()
    docs = si.search(query, k=3)
    context = "\n\n".join(docs)

    prompt = f"""
You are an inventory assistant for a manufacturing company. Use the following live data to answer the question:

Context:
{context}

Question:
{query}

Be specific, show values if relevant, and explain in plain language.
"""

    model = genai.GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    answer = response.text.strip()

    st.session_state.chat_history.append({"query": query, "answer": answer})
    st.markdown(f"**Bot:** {answer}")

# Chat history
if st.checkbox("Show Chat History", value=True):
    for chat in st.session_state.chat_history:
        st.markdown(f"**You:** {chat['query']}")
        st.markdown(f"**Bot:** {chat['answer']}")
        st.markdown("---")
