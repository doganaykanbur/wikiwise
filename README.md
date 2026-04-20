# 📚 WikiTool — Local RAG for Any Wiki Page

WikiTool is a **fully local** Retrieval-Augmented Generation (RAG) application that lets you paste any **Wikipedia** or **Fandom Wiki** URL and ask natural-language questions about its content. Answers are generated entirely on your machine using [Ollama](https://ollama.com/) + **Mistral 7B** — no API keys, no cloud, no data leaves your computer.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Ollama-Mistral_7B-blueviolet" />
  <img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

---

## ✨ Features

| Feature | Description |
|---|---|
| **Universal Scraper** | Automatically detects Wikipedia (any language) and Fandom pages, then extracts full content within seconds. |
| **Hybrid Retrieval** | Combines semantic search (ChromaDB + Sentence-Transformers) with keyword matching (BM25) for highly relevant results. |
| **Agentic RAG** | When the initial answer is uncertain, the LLM autonomously suggests and scrapes additional wiki pages to improve accuracy. |
| **Query Rewriting** | Expands user queries via LLM to improve retrieval coverage before searching the knowledge base. |
| **100% Offline** | After the initial page download, all processing happens locally — your data never leaves your machine. |
| **Modern Chat UI** | A dark-themed Streamlit interface with gradient styling, skeleton loaders, and source chips for a premium experience. |

---

## 🏗️ Architecture

```
User Question
     │
     ▼
┌──────────────┐     ┌──────────────────┐
│ Query Rewriter│────▶│ Hybrid Retriever │
│  (LLM-based) │     │ α·Semantic + β·BM25│
└──────────────┘     └───────┬──────────┘
                             │ Top-K Chunks
                             ▼
                     ┌──────────────────┐
                     │ Context Builder  │
                     │ Score filter +   │
                     │ source extraction│
                     └───────┬──────────┘
                             │
                             ▼
                     ┌──────────────────┐
                     │ Answer Generator │
                     │ Ollama / Mistral │
                     └───────┬──────────┘
                             │
                    ┌────────┴────────┐
                    ▼                 ▼
              Answer Text      Confidence < θ?
                                      │ Yes
                                      ▼
                              ┌──────────────┐
                              │ Agentic Loop │
                              │ Suggest pages│
                              │ Scrape & add │
                              │ Re-retrieve  │
                              └──────────────┘
```

### Module Breakdown

| File | Role |
|---|---|
| `app.py` | Streamlit chat UI — URL input, session management, chat rendering |
| `src/scraper.py` | Unified entry point — auto-detects Wikipedia vs. Fandom |
| `src/wiki_scraper.py` | Wikipedia-specific scraper with section-level extraction |
| `src/fandom_scraper.py` | Fandom wiki scraper + search API integration |
| `src/chunker.py` | Content splitter with section-aware chunking strategy |
| `src/vector_store.py` | ChromaDB wrapper — embedding, indexing, similarity search |
| `src/keyword_retriever.py` | BM25-based keyword search engine |
| `src/hybrid_retriever.py` | Merges semantic + keyword scores: `α·semantic + β·BM25` |
| `src/context_builder.py` | Filters and formats top chunks into LLM-ready context |
| `src/prompt_template.py` | Prompt engineering templates for answer generation |
| `src/answer_generator.py` | Orchestrates context building → prompt → Ollama call |
| `src/query_rewriter.py` | LLM-powered query expansion for better recall |
| `src/agentic_rag.py` | Confidence analysis + dynamic page scraping loop |
| `src/ollama_client.py` | HTTP client for Ollama `/api/generate` endpoint |
| `src/llm_config.py` | Dataclass configs for Ollama, context builder, prompts |
| `src/config.py` | Embedding and ChromaDB configuration |

---

## 🛠️ Installation

### Prerequisites

- **Python 3.10+**
- **Ollama** installed and running — download from [ollama.com](https://ollama.com/download)

### 1. Pull the Mistral model

```bash
ollama pull mistral
```

### 2. Clone & install dependencies

```bash
git clone https://github.com/doganaykanbur/wikitool.git
cd wikitool
pip install -r requirements.txt
```

---

## 🚀 Usage

```bash
streamlit run app.py
```

The app opens in your browser (default: `http://localhost:8501`).

### Step-by-step

1. **Paste a URL** — any Wikipedia or Fandom wiki page.
   - Example: `https://en.wikipedia.org/wiki/Breaking_Bad`
   - Example: `https://breakingbad.fandom.com/wiki/Walter_White`
2. **Click "Yükle ve Başla"** (Load & Start) — the page is scraped, chunked, and indexed (5–15 seconds depending on length).
3. **Ask questions** in the chat box — Mistral generates grounded answers from the scraped content.
4. **Source chips** appear below each answer linking back to the original wiki sections.

---

## ⚙️ Configuration

All settings can be customized via **environment variables** or by editing the dataclass defaults:

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API endpoint |
| `OLLAMA_MODEL` | `mistral` | LLM model name |
| `OLLAMA_TEMPERATURE` | `0.0` | Generation temperature |
| `OLLAMA_MAX_TOKENS` | `300` | Max response tokens |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-Transformers model |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage path |
| `CONTEXT_TOP_K` | `15` | Chunks passed to LLM |
| `CONTEXT_MIN_SCORE` | `0.3` | Minimum relevance score |

---

## 🧪 Tech Stack

- **LLM**: [Ollama](https://ollama.com/) + Mistral 7B (fully local)
- **Embeddings**: [Sentence-Transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`)
- **Vector DB**: [ChromaDB](https://www.trychroma.com/)
- **Keyword Search**: [Rank-BM25](https://github.com/dorianbrown/rank_bm25)
- **Web Scraping**: [BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/) + Requests
- **UI**: [Streamlit](https://streamlit.io/)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">
  <sub>Built with ❤️ by <a href="https://github.com/doganaykanbur">Doğanay Kanbur</a></sub>
</p>
