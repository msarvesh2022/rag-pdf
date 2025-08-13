import os
import asyncio
from pathlib import Path
from typing import List, Tuple, Any

from flask import Flask, request, jsonify, render_template

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA


app = Flask(__name__)

# Ensure Windows has a compatible event loop policy
if os.name == "nt":
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass


def ensure_event_loop() -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)


# -----------------------------
# Configuration
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent
# Use file-relative paths to avoid CWD issues
PDF_PATH = (BASE_DIR / "Source" / "fundamentals-of-deep-learning.pdf").resolve()
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5


def _sanitize_api_key(raw: str) -> str:
    s = (raw or "").strip()
    # Handle lines like GOOGLE_API_KEY=XXXX
    if "=" in s and s.upper().startswith("GOOGLE_API_KEY"):
        s = s.split("=", 1)[1].strip()
    # Strip surrounding quotes
    if (s.startswith("\"") and s.endswith("\"")) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1].strip()
    return s


def read_api_key() -> str:
    # Priority: api.txt -> API_KEY.txt -> API_KEY -> env GOOGLE_API_KEY (all relative to this file)
    candidates: List[Path] = [
        BASE_DIR / "api.txt",
        BASE_DIR / "API_KEY.txt",
        BASE_DIR / "API_KEY",
    ]
    for path in candidates:
        if path.exists():
            key = _sanitize_api_key(path.read_text(encoding="utf-8"))
            if key:
                return key
    return _sanitize_api_key(os.getenv("GOOGLE_API_KEY", ""))


def clean_text(text: str) -> str:
    return text.encode("utf-8", "ignore").decode("utf-8", "ignore")


def build_vectorstore_and_chain(api_key: str) -> Tuple[Any, RetrievalQA]:
    ensure_event_loop()
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}")

    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()
    for doc in documents:
        doc.page_content = clean_text(doc.page_content)

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=api_key,
    )
    # Prefer FAISS; fallback to Chroma if FAISS is unavailable
    vectorstore: Any
    try:
        from langchain_community.vectorstores import FAISS  # type: ignore
        vectorstore = FAISS.from_documents(chunks, embeddings)
    except Exception:
        from langchain_community.vectorstores import Chroma  # type: ignore
        persist_dir = BASE_DIR / "chroma_index"
        persist_dir.mkdir(exist_ok=True)
        vectorstore = Chroma.from_documents(
            chunks,
            embedding=embeddings,
            persist_directory=str(persist_dir),
        )

    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
    llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.1, google_api_key=api_key)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
    )

    return vectorstore, qa_chain


# Lazy globals initialized on first request
VECTORSTORE: Any | None = None
QA_CHAIN: RetrievalQA | None = None
API_KEY: str | None = None


def ensure_initialized():
    global VECTORSTORE, QA_CHAIN, API_KEY
    if QA_CHAIN is not None:
        return
    ensure_event_loop()
    API_KEY = read_api_key()
    if not API_KEY:
        raise RuntimeError("Missing API key. Put your key in 'api.txt' (preferred) or set GOOGLE_API_KEY env var.")
    # Basic sanity check to avoid using the wrong provider key
    if API_KEY.lower().startswith("sk-"):
        raise RuntimeError("Looks like an OpenAI key. Please provide a valid Google Generative AI key in 'api.txt'.")
    VECTORSTORE, QA_CHAIN = build_vectorstore_and_chain(API_KEY)


@app.route("/")
def index():
    pdf_present = PDF_PATH.exists()
    return render_template("index.html", pdf_present=pdf_present, pdf_path=str(PDF_PATH))


@app.route("/chat", methods=["POST"])
def chat():
    try:
        ensure_initialized()
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "Query is required"}), 400

    try:
        ensure_event_loop()
        result = QA_CHAIN({"query": query})
        answer = result.get("result", "")
        sources = []
        for doc in result.get("source_documents", []) or []:
            sources.append({
                "source": Path(doc.metadata.get("source", "")).name,
                "page": doc.metadata.get("page"),
            })
        return jsonify({"answer": answer, "sources": sources})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    status = {
        "pdf_present": PDF_PATH.exists(),
        "vectorstore_ready": QA_CHAIN is not None,
    }
    return jsonify(status)


if __name__ == "__main__":
    # On Windows, run: python flask_app.py
    app.run(host="0.0.0.0", port=5000, debug=True)

