# Analyzer

Local document analysis and RAG system powered by Ollama.

The initial use case is the analysis of political party programmes, with a focus on:

* document ingestion;
* semantic retrieval;
* structured extraction of political proposals;
* topic-based analysis;
* source and page attribution;
* free-form questions about documents;
* comparison between multiple political programmes.

## Stack

* Python
* Ollama
* Qwen3.8 27B
* Qwen3 Embedding
* PyMuPDF
* Pydantic
* NumPy
* SQLite
* Typer
* Rich

## Project structure

```text
app/
├── analysis/
├── embeddings/
├── ingestion/
├── llm/
├── models/
├── rag/
└── storage/

data/
├── documents/
└── indexes/

outputs/
tests/
```

## Setup

Create the virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For development and tests:

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check app tests
```

Make sure Ollama is installed and running.

Required models:

```bash
ollama pull qwen3.8:27b-mlx
ollama pull qwen3-embedding:0.6b
```

Index a document:

```bash
python -m app.cli index data/documents/document.pdf
```

Inspect the most relevant passages before involving the LLM:

```bash
python -m app.cli search DOCUMENT_ID "What does it propose on taxation?"
```

Ask a sourced question using the complete RAG pipeline:

```bash
python -m app.cli ask DOCUMENT_ID "What does it propose on taxation?"
```

The answer is generated exclusively from the retrieved passages and includes
source identifiers mapped to the original page ranges and sections.

The defaults can be overridden with environment variables:

```text
DATABASE_PATH
DOCUMENTS_PATH
OLLAMA_HOST
EMBEDDING_MODEL
LLM_MODEL
LLM_CONTEXT_SIZE
EMBEDDING_BATCH_SIZE
CHUNK_SIZE
CHUNK_OVERLAP
```

## Goals

The project should support two complementary workflows.

### Document analysis

The complete document is processed to identify its main topics, proposals, objectives and quantitative commitments.

### RAG

Documents are indexed using embeddings so that users can ask questions and retrieve the most relevant source passages before generating an answer.

All significant conclusions should remain traceable to the original document and its page numbers.
