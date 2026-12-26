# 📚 Offline-First Hybrid RAG System

An AI-powered document question-answering system that allows users to upload PDF documents and ask questions based on their content.

This project combines **Retrieval-Augmented Generation (RAG)**, semantic search, BM25 keyword search, Ollama, and Google's Gemini API to generate context-based answers from uploaded documents.

## 🚀 Features

- **PDF Upload:** Upload PDF documents and extract their text.
- **Hybrid Search:** Combines semantic search (60%) and BM25 keyword search (40%) for document retrieval.
- **Local AI Integration:** Uses Ollama to run local language and embedding models.
- **AI-Powered Answers:** Uses Google Gemini to generate answers based on retrieved document context.
- **Multiple Models:** Supports Qwen 2.5 7B and Llama 3.2 3B for local AI tasks.
- **Document Management:** View indexed documents, refresh the index, and manage uploaded files.
- **Online Deployment:** Frontend and API can be deployed using Vercel.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| FastAPI | REST API |
| HTML, CSS, JavaScript | Frontend |
| Tailwind CSS | UI styling |
| Ollama | Local AI model integration |
| Nomic Embed Text | Text embeddings |
| Google Gemini API | AI-generated responses |
| BM25 | Keyword-based retrieval |
| PyPDF | PDF text extraction |
| Vercel | Deployment |
| Git & GitHub | Version control |

## 🧠 AI Models

| Model | Purpose |
|---|---|
| qwen2.5:7b | Local language model |
| llama3.2:3b | Lightweight local language model |
| nomic-embed-text | Text embeddings |
| gemini-2.5-flash | Cloud-based AI responses |

## 📂 Project Structure

```text
RAG-Project/
│
├── api/
│   └── index.py
│
├── docs/
│   └── PDF documents
│
├── public/
│   └── index.html
│
├── .gitignore
├── .vercelignore
├── requirements.txt
├── vercel.json
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/divyansh-A2580/RAG-Project.git
```

```bash
cd RAG-Project
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate it:

**Linux / macOS:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Configure Ollama

Download Ollama from:

https://ollama.com/

Pull the required models:

```bash
ollama pull qwen2.5:7b
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Start the Ollama server:

```bash
ollama serve
```

Ollama normally runs at:

```text
http://localhost:11434
```

### 5. Run the Project Locally

Start the FastAPI application:

```bash
uvicorn api.index:app --reload
```

Open your browser:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## 🔑 Gemini API Configuration

For cloud-based AI responses, get a Gemini API key from:

https://aistudio.google.com/apikey

The application supports providing the API key through its interface in Online Mode.

Alternatively, configure it as an environment variable:

```bash
export GEMINI_API_KEY="your_api
