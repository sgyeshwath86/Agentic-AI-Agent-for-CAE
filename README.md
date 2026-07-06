# CAE Chat Bot using RAG

A Retrieval-Augmented Generation (RAG)  CAE chatbot for analysts support. It answers questions about CAE reports and materials by retrieving relevant context from 2 knowledge sources and generating responses with Google's Gemini 3.5 flash model.

## Architecture

```
User question
     │
     ▼
Merged Retriever (top-k from each store)
  ├── ChromaDB · mat_excel        (Material database in xls)
  ├── ChromaDB · pdf_reports    (CAE reports in pdf)
     │
     ▼
ChatPromptTemplate → gemini 3.5 flash(Google) → Answer
```

**Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` (runs locally via HuggingFace)  
**LLM:** `ChatGoogleGenerativeAI` served by Google

## Project Structure

```
rag-CAE-chatbot/
├── app.py              # Streamlit web UI
├── main.py             # CLI entry point
├── rag_chain.py        # Builds the LangChain RAG chain
├── retriever.py        # Merges the 2 Chroma retrievers
├── ingest_excel.py       # Loads data/MaterialDatabase.xlsx → Chroma 'mat_excel' collection
├── ingest_pdf.py       # Loads all the pdf's in data/ → Chroma 'pdf_reports' collection
├── data/
│   ├── MaterialDatabase.xlsx             # material database
│   ├── pdf's in data folder   # collection of CAE reports (chunked at ingest)
│   ├── chroma_store/       # Persisted Chroma vector database (created at ingest)
├── pyproject.toml
├── uv.lock
└── .env.example
```

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- A Google AI studio API key
- A [HuggingFace token](https://huggingface.co/settings/tokens) (for downloading the embedding model)

## Setup

**1. Clone and install dependencies**

```bash
git clone <repo-url>
cd AgenticAI_CAE_Chatbot
uv sync          # or: pip install -e .
```

**2. Configure environment variables**

```bash
cp .env.example .env
```

Edit `.env` and fill in your keys:

```
GOOGLE_API_KEY=your_google_api_key_here
HF_TOKEN=your_huggingface_token_here
```

**3. Ingest data into Chroma**

Run the 2 ingestion scripts once to build the vector store:

```bash
python ingest_excel.py
python ingest_pdf.py
```

Each script embeds the source data and persists it to `chroma_store/`. Re-run a script only when its source data changes.

## Running the App

**Streamlit web UI**

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`. The sidebar has one-click sample questions and a button to clear the conversation history.

**CLI**

```bash
python main.py
```

Interactive prompt — type a question and press Enter. Type `quit` to exit.

## Data Sources

| Collection | Source file | Granularity |
|---|---|---|
| `excel` | `data/MaterialDatabase.xlsx` | 1 document per FAQ row |
| `reports` | `data/*.pdf` | Chunks of 600 chars with 100-char overlap |

The retriever fetches the top 3 results from each collection (6 context documents total) for every query.
