# Dubai Real Estate AI Chatbot (Text-to-SQL with RAG)

An end-to-end LLM-powered system that converts natural-language real estate questions into validated SQL, executes them against a MySQL database, and returns a human-readable answer. The system uses semantic query caching with Pinecone so that repeated or similar questions skip the LLM call entirely.

The pipeline is exposed as a REST API built with FastAPI and is built for Dubai property data covering both rental and sales transactions.

---

## Table of Contents

1. [Key Features](#key-features)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Tech Stack](#tech-stack)
5. [Setup and Installation](#setup-and-installation)
6. [How It Works](#how-it-works)
7. [Database Schema](#database-schema)
8. [Security Notes](#security-notes)
9. [Future Improvements](#future-improvements)

---

## Key Features

- **Natural Language to SQL** generation using GPT-4 with schema-aware prompting and OpenAI function calling
- **Location intelligence** that extracts and validates locations from free-text queries using NER (Flair and spaCy), fuzzy matching (RapidFuzz), and embedding similarity
- **Semantic query caching with Pinecone** that checks for a previously asked similar query via vector search before generating new SQL, reducing redundant LLM calls
- **SQL safety validation** that strips destructive keywords (DROP, DELETE, ALTER, and others), enforces LIMIT and ORDER BY rules, and auto-injects location filters
- **Result formatting** that converts raw SQL rows into a clean, plain-English or JSON response using GPT-4
- **REST API** built with FastAPI for easy integration into other systems
- **Query history logging** to Excel for auditing and analysis
- **Text-to-JSON utility** for converting unstructured text into structured JSON

---

## Architecture

The diagram below shows the full request lifecycle, from the moment a user asks a question to the moment a formatted answer is returned and cached.

![Architecture diagram of the Dubai Real Estate AI Chatbot](dubai_real_estate_chatbot_architecture.svg)

**Pipeline summary:**

| Stage | Component | Responsibility |
|---|---|---|
| 1 | FastAPI endpoint (`app.py`) | Receives the user query over HTTP |
| 2 | Pipeline orchestrator (`main.py`) | Coordinates the full request lifecycle |
| 3 | Semantic cache check (`pinecone_db.py`) | Checks Pinecone for a near-identical past query |
| 4a | Cache hit | Reuses the previously stored SQL, skipping the LLM call |
| 4b | Location extraction (`locations.py`) | Identifies and validates place names in the query |
| 5 | SQL generation (`gpt.py`) | Builds a schema-aware prompt and calls GPT-4 with function calling |
| 6 | SQL validation (`gpt.py`) | Blocks destructive keywords and enforces query safety rules |
| 7 | MySQL execution (`database.py`) | Runs the validated query through a pooled connection |
| 8 | Result formatting (`gpt.py`) | Converts raw rows into a plain-English or JSON response |
| 9 | Logging and caching | Saves the query to Excel and upserts new queries into Pinecone |

---

## Project Structure

```
.
├── app.py                      FastAPI app, exposes /process_query/ endpoint
├── main.py                     Core pipeline orchestration and Excel logging
├── gpt.py                      SQLGenerator: NL-to-SQL via GPT-4 and result formatting
├── locations.py                Location extraction and validation (Flair, spaCy, embeddings)
├── pinecone_db.py               Pinecone vector store wrapper for semantic query caching
├── database.py                 MySQL connection pooling and query execution
├── jsonformat.py                Utility: free text to structured JSON via GPT-4
├── schema_and_description.txt   Database schema, column descriptions, and sample queries
├── assets/
│   └── architecture.svg         Architecture diagram used in this README
├── requirements.txt
├── .env.example                 Template for required environment variables
└── .gitignore
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | OpenAI GPT-4 (function calling) |
| API Framework | FastAPI |
| Vector Database | Pinecone (semantic caching) |
| NLP and NER | spaCy, Flair (ner-english-ontonotes) |
| Fuzzy Matching | RapidFuzz |
| Database | MySQL, via mysql-connector-python and SQLAlchemy |
| Data Handling | Pandas, NumPy |
| Embeddings | OpenAI text-embedding-ada-002 |
| Configuration | python-dotenv |

---

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/dubai-real-estate-ai-chatbot.git
cd dubai-real-estate-ai-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and fill in your own credentials:

```bash
cp .env.example .env
```

Required variables:

- `OPENAI_API_KEY`
- `PINECONE_API_KEY`
- `DATABASE_URI`
- `DB_HOST`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`

### 5. Run the API

```bash
uvicorn app:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

### 6. Query the API

```bash
curl -X POST "http://127.0.0.1:8000/process_query/" \
  -H "Content-Type: application/json" \
  -d '{"user_query": "Give me top 10 locations with more sales"}'
```

Or run the interactive CLI version directly:

```bash
python main.py
```

---

## How It Works

1. **User submits a query**, for example: "What's the average price per sqft in Dubai Marina for a 2-bedroom apartment?"
2. **Cache check.** `pinecone_db.py` embeds the query and searches for a near-identical past query. If found, the cached SQL is reused and no LLM call is made.
3. **Location extraction.** `locations.py` pulls out place names using NER and noun-chunk parsing, then validates them through fuzzy matching and embedding similarity against known Dubai locations.
4. **SQL generation.** `gpt.py` builds a schema-aware prompt, using `schema_and_description.txt`, and calls GPT-4 with function calling enabled to produce a structured SQL query.
5. **Validation.** The generated SQL is sanitized: destructive keywords are blocked, location filters are injected, and LIMIT and ORDER BY rules are enforced.
6. **Execution.** `database.py` runs the validated query against MySQL through a connection pool.
7. **Formatting.** Results are passed back to GPT-4 to generate a clean, plain-English or JSON answer.
8. **Logging and caching.** The query, SQL, and result are saved to `query_results.xlsx`, and new, non-cached queries are upserted into Pinecone for future reuse.

---

## Database Schema

Two core tables back this system:

- **rental_transactions** — rental contracts, monthly rent, lease duration, property attributes, and location hierarchy (levels 3 to 6).
- **sales_transactions** — sale transactions, transaction amount, property completion status, area details, and location hierarchy.

Full column-level documentation with descriptions is in [`schema_and_description.txt`](./schema_and_description.txt).

---

## Security Notes

- All credentials are loaded from environment variables; no secrets are hardcoded anywhere in the codebase.
- Generated SQL is checked against a blocklist of destructive keywords before execution.
- `.env` is excluded through `.gitignore`; the real environment file should never be committed.
- The current SQL safety check is a keyword blocklist, which is reasonable for a development or portfolio project but should be replaced with parameterized queries or stricter query-structure validation before any production deployment.

---

## Future Improvements

- Add automated test coverage for SQL validation edge cases
- Containerize with Docker for easier deployment
- Add a lightweight front-end (Streamlit or Gradio) for non-technical users
- Expand to multi-turn conversational context for follow-up questions
- Replace the keyword blocklist with parameterized queries for production use
