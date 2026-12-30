
# Local PDF AI Chatbot

A local-first PDF Question Answering application built with Streamlit, Python, ChromaDB, Sentence Transformers, and Ollama.

Upload PDF documents, index their content, and ask questions based on the information inside your PDFs.

## Features

- Upload multiple PDF documents.
- Extract text from PDF files.
- Split extracted text into overlapping chunks.
- Generate semantic embeddings using Sentence Transformers.
- Store embeddings in a persistent ChromaDB vector database.
- Search relevant PDF content using semantic retrieval.
- Generate answers using a local Ollama LLM.
- Display source filenames and page references.
- Delete indexed PDF documents.
- Keep PDF content and embeddings stored locally.

## Technologies Used

- Python
- Streamlit
- PyMuPDF
- LangChain Text Splitters
- Sentence Transformers
- ChromaDB
- Ollama
- Llama 3.2

## Requirements

- Python 3.10 or newer
- VS Code
- Internet connection for initial dependency and model downloads
- Ollama (optional, for AI-generated answers)

## Installation on Windows

### 1. Clone the repository

```powershell
git clone https://github.com/mfarzam2010-jpg/Local_PDF_AI_Chatbot.git
```

### 2. Open the project folder

```powershell
cd Local_PDF_AI_Chatbot
```

### 3. Create a virtual environment

```powershell
py -m venv .venv
```

### 4. Activate the virtual environment

```powershell
.venv\Scripts\activate
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### 5. Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### 6. Install dependencies

```powershell
pip install -r requirements.txt
```

## Optional: Setup Ollama

Install Ollama from:

https://ollama.com

Download the Llama 3.2 model:

```powershell
ollama pull llama3.2
```

Keep Ollama running while using the application.

Without Ollama, semantic retrieval can still find relevant passages from indexed PDFs.

## Run the Application

Start the Streamlit website:

```powershell
streamlit run app.py
```

Open the local URL shown in your terminal. Usually:

http://localhost:8501

## How to Use

1. Start the application.
2. Upload one or more PDF documents.
3. Index the uploaded documents.
4. Enter a question related to your PDFs.
5. View the generated answer and relevant source information.

## Project Structure

```text
Local_PDF_AI_Chatbot/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── pdf_qa_data/
    ├── uploads/
    └── chroma_db/
```

The `pdf_qa_data` directory is generated locally when the application runs.

## Privacy and Security

- PDF documents are processed locally.
- Embeddings and the ChromaDB database are stored locally.
- Optional Ollama requests are sent to the local Ollama server.
- Initial installation and model downloads require internet access.
- Do not expose the Streamlit server to a public network without suitable authentication and network security.

## Limitations

- Scanned PDFs that contain only images require OCR.
- OCR functionality is not included in this version.
- AI-generated answers require Ollama and a downloaded language model.

## License

This project is developed for educational purposes.
