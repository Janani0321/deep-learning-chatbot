# test_embed.py
from langchain_openai import OpenAIEmbeddings
import os

# make sure the env var is present in the shell you run from
print("OPENAI_API_KEY seen by process:", bool(os.environ.get("OPENAI_API_KEY")))

EMBED_MODEL = "text-embedding-3-small"

try:
    emb = OpenAIEmbeddings(model=EMBED_MODEL)
    docs = ["Hello world", "This is a test embedding"]
    vectors = emb.embed_documents(docs)
    print("Got", len(vectors), "vectors.")
    for i, v in enumerate(vectors):
        print(i, "len:", len(v))
except Exception as e:
    print("ERROR:", type(e).__name__, e)
    raise
