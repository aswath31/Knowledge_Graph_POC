# For LLM API
NIM_API_TYPE=nim-generic|openai-completion|openai-chat
# If nim-generic:
NIM_API_KEY=...         # your NIM key
NIM_BASE_URL=https://api.nim.example   # your NIM base URL
NIM_MODEL=nim-1

# If using OpenAI endpoints:
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini

# For embeddings provider:
EMBEDDINGS_PROVIDER=local|openai
OPENAI_API_KEY=...      # if using openai provider for embeddings
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

# File paths (optional)
FAISS_INDEX_PATH=faiss.index
META_PATH=meta.jsonl
EMB_PATH=embeddings.npy
GRAPH_PATH=kg.graphml
