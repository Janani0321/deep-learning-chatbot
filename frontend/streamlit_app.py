import requests
import streamlit as st
from io import BytesIO

API = st.secrets.get("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Syllabus Chatbot", page_icon="🎓")
st.title("🎓 Syllabus‑Scoped Chatbot")

with st.sidebar:
    st.header("Upload Syllabus")
    files = st.file_uploader("PDF/DOCX/TXT", type=["pdf","docx","txt"], accept_multiple_files=True)
    if st.button("Ingest"):
        if files:
            m = {"files": [("files", (f.name, f.getvalue())) for f in files]}
            resp = requests.post(f"{API}/ingest", files=m["files"])  # type: ignore
            st.success(resp.json())
        else:
            st.warning("Choose at least one file.")

chat_tab, gen_tab = st.tabs(["Chat", "Generate"])

with chat_tab:
    q = st.text_input("Ask a question strictly from the syllabus:")
    if st.button("Ask") and q:
        r = requests.post(f"{API}/chat", json={"question": q})
        st.write(r.json().get("answer", "(no answer)"))

with gen_tab:
    col1, col2 = st.columns(2)
    with col1:
        topic = st.text_input("Topic / Unit / Heading")
    with col2:
        mode = st.selectbox("Mode", ["notes","questions","answers","mindmap","flowchart"])
    if st.button("Generate") and topic:
        r = requests.post(f"{API}/generate", json={"topic": topic, "mode": mode})
        data = r.json()
        st.subheader("Output")
        st.write(data.get("text",""))
        if data.get("dot"):
            st.subheader("Visualization")
            try:
                st.graphviz_chart(data["dot"])  # Streamlit Graphviz renderer
            except Exception as e:
                st.error(f"Graphviz rendering failed: {e}")
