## PDF QA Multi-Agent System

Reads PDFs, embeds their content, and answers user questions using LangChain + LangGraph multi-agent workflows.

### Components
- **PDF Loader Agent** (`app/agents/pdf_loader_agent.py`): extracts + cleans text with PyPDF, tracks metadata.
- **Embedding & Indexing Agent** (`app/agents/embedding_agent.py`): chunks text, builds embeddings (HuggingFace/OpenAI) and stores them in FAISS/Chroma.
- **Question Answering Agent** (`app/agents/qa_agent.py`): retrieves relevant chunks and generates answers via the configured LLM (OpenAI/Anthropic/Llama).
- **LangGraph Workflow** (`app/services/graph.py`): orchestrates the agents.
- **UI** (`app/ui/streamlit_app.py`): Streamlit front-end for upload + Q&A.

### Quickstart
1. `python -m venv .venv && .venv\\Scripts\\activate`
2. `pip install -r requirements.txt`
3. Copy `.env.example` → `.env` and fill keys.
4. CLI: `python main.py --pdf path/to/file.pdf --question "What is the summary?" --pretty`
5. UI: `streamlit run app/ui/streamlit_app.py`

### Env Vars
See `.env.example` for `LLM_PROVIDER`, API keys, embedding/vector choices, and chunk sizes.

### Architecture Flow
1. **Load** → parse PDF, clean text, send metadata.
2. **Embed** → chunk + embed + persist index.
3. **Answer** → user question → retrieve top chunks → LLM answer with citations.

Use FAISS by default; switch to Chroma via `VECTORSTORE_BACKEND=chroma`. HuggingFace embeddings work offline; set `EMBEDDING_MODEL` to any SentenceTransformer or choose OpenAI embeddings.

