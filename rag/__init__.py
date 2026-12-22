"""RAG core package built on LangChain v1.x (Core/HF/Qdrant/AWS) and LangGraph v1.x.

Note: Keep top-level imports lazy so lean container images (such as Dockerfile.worker,
which intentionally copies only rag/embeddings.py and rag/vector_store.py without
langchain-aws or langgraph) can import rag submodules cleanly.
"""
