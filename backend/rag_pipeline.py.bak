import os
from typing import List, Dict, Any
from pathlib import Path
from dataclasses import dataclass

# Preferred embeddings/llm package used previously in your code
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
# dotenv
from dotenv import load_dotenv

# --- Compatibility: Document shim ---
try:
    from langchain.schema import Document
except Exception:
    @dataclass
    class Document:
        page_content: str
        metadata: dict = None

# --- Try multiple known locations for the Chroma wrapper ---
Chroma = None
try:
    from langchain_chroma.vectorstores import Chroma
except Exception:
    try:
        from langchain_community.vectorstores import Chroma
    except Exception:
        try:
            from langchain.vectorstores import Chroma
        except Exception:
            Chroma = None  # we'll fallback to chromadb client below

# Try to import chromadb for fallback
try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
except Exception:
    chromadb = None

# local helpers / fallback wrapper using chromadb directly
class SimpleChromaWrapper:
    def __init__(self, embedding_fn, collection_name: str = "syllabus"):
        if chromadb is None:
            raise ImportError("chromadb is required for fallback SimpleChromaWrapper. Install chromadb.")
        self.embedding_fn = embedding_fn
        self.persist_dir = str(Path(__file__).parent / "db" / "chroma_db")
        settings = ChromaSettings(chroma_db_impl="duckdb+parquet", persist_directory=self.persist_dir)
        self.client = chromadb.Client(settings)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_documents(self, docs: List[Document]):
        texts = [d.page_content for d in docs]
        metadatas = [d.metadata or {} for d in docs]
        # embeddings: try batch embedding method if available
        if hasattr(self.embedding_fn, "embed_documents"):
            embs = self.embedding_fn.embed_documents(texts)
        else:
            # fallback to calling embed_query or the embedding call per text
            embs = []
            for t in texts:
                if hasattr(self.embedding_fn, "embed_query"):
                    embs.append(self.embedding_fn.embed_query(t))
                else:
                    embs.append(self.embedding_fn(t))
        ids = [f"doc_{i}" for i in range(len(texts))]
        self.collection.add(documents=texts, metadatas=metadatas, ids=ids, embeddings=embs)

    def similarity_search(self, query: str, k: int = 6) -> List[Document]:
        # compute embedding for query
        if hasattr(self.embedding_fn, "embed_query"):
            qemb = self.embedding_fn.embed_query(query)
        else:
            qemb = self.embedding_fn(query)
        results = self.collection.query(query_embeddings=[qemb], n_results=k)
        out = []
        docs_list = results.get("documents", [])
        metas_list = results.get("metadatas", [])
        # chromadb returns lists nested per query; take first query result
        if docs_list and isinstance(docs_list[0], list):
            docs = docs_list[0]
            metas = metas_list[0] if metas_list else [{}]*len(docs)
        else:
            docs = docs_list
            metas = metas_list
        for d, m in zip(docs, metas):
            out.append(Document(page_content=d, metadata=m))
        return out

    def persist(self):
        try:
            self.client.persist()
        except Exception:
            pass

# --- Project paths & config ---
load_dotenv()
DB_DIR = Path(__file__).parent / "db"
DATA_DIR = Path(__file__).parent / "data"
DB_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# create embeddings instance
embeddings = None
if OpenAIEmbeddings is not None:
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL)

SYSTEM_STRICT = (
    "You are a strict syllabus chatbot. Answer ONLY using the provided context. "
    "If the answer is not present, say: 'This is not covered in the syllabus provided.'"
)

# Use ChatPromptTemplate if available, else simple template string fallback
try:
    from langchain.prompts import ChatPromptTemplate
    QA_PROMPT = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_STRICT),
        ("user", "Question: {question}\n\nContext:\n{context}")
    ])
    def format_messages(question: str, context: str):
        return QA_PROMPT.format_messages(question=question, context=context)
except Exception:
    def format_messages(question: str, context: str):
        # return a simple string; ChatOpenAI.invoke may accept messages or string depending on wrapper
        return f"SYSTEM: {SYSTEM_STRICT}\n\nQUESTION: {question}\n\nCONTEXT:\n{context}"

# RAG Engine
class RAGEngine:
    def __init__(self, collection_name: str = "syllabus"):
        self.collection_name = collection_name
        # prefer Chroma wrapper if available
        if Chroma is not None:
            # langchain wrappers expect embedding function objects; the argument name differs across wrappers,
            # many expect embedding_function=embeddings or embeddings.embed_query depending on wrapper. We try the common
            try:
                self.store = Chroma(collection_name=collection_name, embedding_function=embeddings, persist_directory=str(DB_DIR))
            except Exception:
                # try alternate arg names or fallback to SimpleChromaWrapper
                try:
                    self.store = Chroma(collection_name=collection_name, embedding_function=embeddings, persist_directory=str(DB_DIR))
                except Exception:
                    self.store = SimpleChromaWrapper(embeddings, collection_name=collection_name)
        else:
            self.store = SimpleChromaWrapper(embeddings, collection_name=collection_name)

        # LLM
        try:
            self.llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.1)
        except Exception:
            self.llm = None

    def ingest_files(self, file_paths: List[Path]) -> int:
        docs: List[Document] = []
        from .syllabus_loader import load_syllabus, split_into_chunks
        for p in file_paths:
            text = load_syllabus(p)
            chunks = split_into_chunks(text)
            meta = {"source": p.name}
            docs.extend(Document(page_content=c, metadata=meta) for c in chunks)
        # many wrappers support add_documents(list[Document])
        if hasattr(self.store, "add_documents"):
            self.store.add_documents(docs)
        else:
            # try older API names
            try:
                self.store.add_texts([d.page_content for d in docs], metadatas=[d.metadata for d in docs])
            except Exception as e:
                raise RuntimeError("Store does not support add_documents/add_texts API") from e
        # persist if supported
        if hasattr(self.store, "persist"):
            self.store.persist()
        return len(docs)

    def retrieve(self, query: str, k: int = 6) -> List[Document]:
        # prefer store.similarity_search
        if hasattr(self.store, "similarity_search"):
            return self.store.similarity_search(query, k=k)
        # try alternate names
        if hasattr(self.store, "similarity_search_with_score"):
            results = self.store.similarity_search_with_score(query, k=k)
            return [r[0] for r in results]
        # fallback: empty
        return []

    def answer(self, question: str) -> str:
        ctx_docs = self.retrieve(question, k=6)
        ctx = "\n\n".join(f"[From {d.metadata.get('source') if d.metadata else 'unknown'}]\n{d.page_content}" for d in ctx_docs)
        messages = format_messages(question=question, context=ctx)
        if self.llm is None:
            raise RuntimeError("LLM (ChatOpenAI) is not available. Install/enable langchain_openai or set OPENAI credentials.")
        # try same API surface as before
        try:
            resp = self.llm.invoke(messages)
            return getattr(resp, "content", str(resp))
        except Exception:
            try:
                # some wrappers use generate / __call__
                out = self.llm(messages)
                if isinstance(out, str):
                    return out
                return getattr(out, "content", str(out))
            except Exception as e:
                raise RuntimeError("LLM invocation failed") from e

    def generate(self, topic: str, mode: str) -> str:
        task_map = {
            "notes": f"Write structured, concise study notes for: {topic}",
            "questions": f"Create 10 unique exam questions (mix MCQ, short, long) for: {topic}",
            "answers": f"Provide thorough model answers for typical questions on: {topic}",
            "mindmap": f"Produce a hierarchical mind map outline (parent→child lines) for: {topic}",
            "flowchart": f"Describe a stepwise process (nodes with arrows) for: {topic}",
        }
        task = task_map.get(mode, f"Explain: {topic}")
        ctx_docs = self.retrieve(topic, k=8)
        ctx = "\n\n".join(d.page_content for d in ctx_docs)
        messages = format_messages(question=task, context=ctx)
        if self.llm is None:
            raise RuntimeError("LLM (ChatOpenAI) is not available.")
        try:
            resp = self.llm.invoke(messages)
            return getattr(resp, "content", str(resp))
        except Exception:
            out = self.llm(messages)
            return getattr(out, "content", str(out))
