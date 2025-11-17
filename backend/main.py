import os
from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from .rag_pipeline import RAGEngine
from .graph_tools import to_mindmap_dot, to_flowchart_dot
from .agent_graph import agent_app, AgentState

load_dotenv()

app = FastAPI(title="Syllabus Chatbot API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGEngine()
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True, parents=True)

class ChatBody(BaseModel):
    question: str

class GenBody(BaseModel):
    topic: str
    mode: str  # notes|questions|answers|mindmap|flowchart

@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...)):
    paths = []
    for f in files:
        p = DATA_DIR / f.filename
        with p.open("wb") as out:
            out.write(await f.read())
        paths.append(p)
    n = rag.ingest_files(paths)
    return {"status": "ok", "chunks_indexed": n}

@app.post("/chat")
async def chat(body: ChatBody):
    state = AgentState(mode="qa", query=body.question)
    out = agent_app.invoke(state)
    return {"answer": out.result}

@app.post("/generate")
async def generate(body: GenBody):
    state = AgentState(mode=body.mode, query=body.topic)
    out = agent_app.invoke(state)
    text = out.result or ""

    if body.mode == "mindmap":
        lines = [ln for ln in text.splitlines() if "->" in ln]
        return {"text": text, "dot": to_mindmap_dot(lines, root=body.topic)}
    if body.mode == "flowchart":
        steps = [ln for ln in text.splitlines() if ln.strip()]
        return {"text": text, "dot": to_flowchart_dot(steps)}
    return {"text": text}
