# Local PDF AI Chatbot

## Windows / VS Code setup
1. Install Python 3.10+ and open this folder in VS Code.
2. Open Terminal and run:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt and run `.venv\Scripts\activate.bat`.

## Optional local LLM
Install Ollama from https://ollama.com, then run:

```bash
ollama pull llama3.2
```

Keep Ollama running. If you do not enable LLM generation, semantic retrieval still works and shows relevant passages.

## Start website

```bash
streamlit run app.py
```

Open the local address printed in the terminal, usually http://localhost:8501.

## Features
- Upload multiple PDFs
- Extract text and split into overlapping chunks
- Sentence Transformer embeddings
- Persistent ChromaDB vector store
- Semantic retrieval and optional local Ollama answers
- Source filename and page references
- Delete indexed PDFs

## Notes
First-time setup needs internet to install packages and download the embedding model. PDF content, embeddings and vector DB are stored locally. The optional LLM is called through localhost. Scanned PDFs need OCR, which is not included. Do not expose the local Streamlit server to a public network without authentication and network protections.
