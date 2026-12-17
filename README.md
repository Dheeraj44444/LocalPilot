# LocalPilot

**A local-first AI productivity assistant built with Python, FastAPI, Ollama, MCP, and ChromaDB.**

LocalPilot uses a locally hosted language model to understand natural-language requests, manage tasks through tools, and answer questions about uploaded PDF documents using retrieval-augmented generation (RAG).

The project is designed to run locally, using Ollama for language generation and embeddings rather than relying on a hosted LLM API.

## Features

- **AI chat:** Send natural-language prompts to Qwen3:4B through Ollama.
- **Tool-using agent:** The agent can select and call MCP tools based on the user's request.
- **Task management:** Create, list, update, complete, and delete tasks. Tasks support low, medium, and high priorities.
- **Conversation history:** Store conversations and messages in a SQL database through SQLAlchemy.
- **PDF knowledge base:** Upload PDF files, extract their text, split it into overlapping chunks, and generate embeddings locally.
- **Semantic search:** Store and retrieve document chunks using ChromaDB.
- **Document Q&A:** Generate answers from retrieved document passages and return source filenames and page numbers.
- **API documentation:** Explore the backend endpoints through FastAPI's interactive Swagger UI.

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| API framework | FastAPI |
| Main language model | Qwen3:4B via Ollama |
| Embedding model | nomic-embed-text via Ollama |
| Agent tool integration | Model Context Protocol (MCP) |
| Vector database | ChromaDB |
| Document extraction | PyMuPDF |
| Relational database | SQLite by default, through SQLAlchemy |
| API communication | HTTPX |

## Architecture

```text
                     User request
                          |
                          v
                    FastAPI backend
                     /          \
                    /            \
               /chat, /agent   Document endpoints
                    |            |
                    v            v
               Ollama API    PDF extraction
                Qwen3:4B          |
                    |             v
                    |       Text chunking
                    |             |
                    |             v
                    |      Ollama embeddings
                    |      nomic-embed-text
                    |             |
                    |             v
                    |         ChromaDB
                    |             |
                    |       Retrieved context
                    |             |
                    +-------> Qwen3:4B
                                  |
                                  v
                            Generated answer

       /agent <----> MCP server <----> Task database
                         |
                         +----------> Document search
```

For agent requests, the FastAPI backend discovers the available MCP tools, provides the permitted tools to the model, and executes the selected tool through the MCP client. The tool result is then sent back to the model to produce a response.

## Prerequisites

Install the following before running the project:

- Python 3.10 or newer
- [Ollama](https://ollama.com/download)
- Git (optional, for cloning the repository)

Pull the models used by the project:

```bash
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

Make sure Ollama is running. By default, the application expects it at `http://localhost:11434`.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/LocalPilot.git
cd LocalPilot
```

Replace `YOUR_USERNAME` with your GitHub username. If you have already downloaded the source, open a terminal in the project directory instead.

### 2. Create and activate a virtual environment

From the project root:

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r backend/requirements.txt
```

### 4. Start the MCP server

Open a terminal in the `backend` directory:

```bash
cd backend
python -m app.mcp_server
```

The MCP server uses Streamable HTTP and listens at:

```text
http://127.0.0.1:8001/mcp
```

Keep this terminal running.

### 5. Start the FastAPI backend

Open a second terminal, activate the same virtual environment, and navigate to the `backend` directory:

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

The API will be available at:

- API base URL: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

Keep both the MCP server and FastAPI backend running while using the agent.

## Configuration

The main API reads these optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL used by chat and agent requests |
| `OLLAMA_MODEL` | `qwen3:4b` | Model used by chat and agent requests |
| `DATABASE_URL` | SQLite database at `backend/tasks.db` | SQLAlchemy database connection string |

For example, in Windows PowerShell, set an override before starting the backend:

```powershell
$env:OLLAMA_BASE_URL = "http://localhost:11434"
$env:OLLAMA_MODEL = "qwen3:4b"
```

The document embedding and RAG service currently uses `http://localhost:11434`, `nomic-embed-text`, and `qwen3:4b` directly in its service configuration.

## API Endpoints

### General and AI

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Check whether the API is running |
| `POST` | `/chat` | Send a message directly to the local language model |
| `POST` | `/agent` | Send a message to the tool-using agent; optionally continue a conversation with `conversation_id` |

Example `/chat` request:

```json
{
  "message": "Explain what an MCP tool is."
}
```

Example `/agent` request:

```json
{
  "message": "Create a high-priority task to prepare for my interview."
}
```

### Tasks

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/tasks` | Create a task |
| `GET` | `/tasks` | List tasks; supports `completed`, `limit`, and `offset` query parameters |
| `GET` | `/tasks/{task_id}` | Get one task by ID |
| `PATCH` | `/tasks/{task_id}` | Update a task |
| `DELETE` | `/tasks/{task_id}` | Delete a task |

Tasks have a title, optional description, priority (`low`, `medium`, or `high`), completion status, and creation timestamp.

### Documents

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/documents/upload` | Upload a PDF (maximum 10 MB) and add its text to the vector database |
| `POST` | `/documents/search` | Retrieve relevant passages from uploaded PDFs |
| `POST` | `/documents/ask` | Ask a question using retrieved document passages as context |

Example `/documents/ask` request:

```json
{
  "question": "What are the main points in my document?",
  "top_k": 5
}
```

PDFs with no extractable text, such as some scanned documents, are not supported by the current text-extraction flow.

## How the RAG pipeline works

1. A PDF is uploaded through `/documents/upload`.
2. PyMuPDF extracts text page by page.
3. Text is normalized and split into chunks of approximately 1,000 characters, with 150 characters of overlap.
4. Ollama generates embeddings for each chunk using `nomic-embed-text`.
5. Chunks, embeddings, and metadata (including filename and page number) are stored in a persistent ChromaDB collection.
6. For a question, the same embedding model converts the query into a vector.
7. ChromaDB retrieves the most relevant passages.
8. Qwen3:4B generates an answer using the retrieved passages and is instructed to cite the provided source labels and avoid filling gaps with outside knowledge.

## MCP Tools

The MCP server exposes the following tools to the agent:

| Tool | Purpose |
|---|---|
| `list_tasks` | List tasks, optionally filtering by completion status |
| `create_task` | Create a task with a title, description, and priority |
| `update_task` | Update a task's title, description, priority, or completion status |
| `delete_task` | Delete a task after explicit confirmation |
| `search_documents` | Search uploaded PDFs and return relevant passages with source metadata |

The agent uses an allowlist of these tools. It also checks for explicit document-search requests so that document questions are routed to document retrieval rather than task tools.

## Project Structure

```text
LocalPilot/
├── backend/
│   ├── app/
│   │   ├── services/
│   │   │   ├── conversation_service.py
│   │   │   ├── rag_service.py
│   │   │   └── task_service.py
│   │   ├── __init__.py
│   │   ├── database.py
│   │   ├── main.py
│   │   ├── mcp_server.py
│   │   ├── models.py
│   │   └── schemas.py
│   └── requirements.txt
├── test_mcp_client.py
├── .env.example
├── .gitignore
└── README.md
```

Runtime data such as the SQLite database and ChromaDB collection is created locally when the application runs. These generated data files should not be committed to the repository.

## Current Scope and Limitations

- The project currently provides a backend API; a separate frontend is not included.
- The agent supports one MCP tool call per request in the current implementation.
- The agent connects to the MCP server at `http://127.0.0.1:8001/mcp`.
- PDF ingestion currently extracts text PDFs; OCR for scanned PDFs is not implemented.
- The document RAG service currently uses the local Ollama defaults described above.
- The project manages tasks; scheduled reminders and notification delivery are not currently implemented.

## Future Improvements

- Add a web-based chat and task dashboard.
- Add automated tests for API routes, agent tool selection, and document retrieval.
- Support OCR for scanned PDFs.
- Add configurable model and embedding settings for the RAG service.
- Support multi-step and multiple tool calls in a single agent turn.
- Add scheduled reminders and notification integrations.

## License

No license has been added yet. Add a license file before presenting the project as open source for reuse by others.
