# Syllabus‑Scoped Chatbot

## Quick Start

1) Create and activate venv
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

2) Install deps
pip install -r requirements.txt

3) Configure keys
cp .env.example .env
# Edit .env and set OPENAI_API_KEY

4) Start backend (in one terminal)
uvicorn backend.main:app --reload

5) Start frontend (in another terminal)
streamlit run frontend/streamlit_app.py

Open the Streamlit link shown (usually http://localhost:8501). Use the sidebar to **upload your syllabus**. Then ask questions or generate notes/questions/mind maps/flowcharts.

### How it stays syllabus‑only
- Uses **Chroma** vector store to retrieve only text from your syllabus.
- Prompts enforce strict grounding: if context is missing → replies **not covered**.

### Tips
- Ingest multiple units/chapters for better coverage.
- Use precise topic names (e.g., "Unit II: Convolutional Neural Networks"), then switch modes to generate items.
- For mind maps, the LLM outputs `Parent -> Child` lines which we convert to Graphviz DOT.

### Switch models
Set `OPENAI_MODEL` and `EMBEDDING_MODEL` in `.env`.

### Optional: Local models (advanced)
You can swap `ChatOpenAI/Embeddings` for local backends (e.g., Ollama). Replace in `backend/rag_pipeline.py`.
