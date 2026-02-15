
# 🤖 QnA RAG Chatbot

A production-ready prototype for automated technical support triage. This system ingests unstructured technical documents (bug reports, feature requests), performs RAG-based Q&A, and extracts structured tickets to route them to the correct engineering teams.



## 🏗️ System Architecture & Design


### High-Level Flow
1.  **Ingestion**: Documents (`.txt`, `.pdf`) are loaded and split into chunks.
2.  **Embedding**: Chunks are embedded using `all-MiniLM-L6-v2` (via HuggingFace) and stored in a local **ChromaDB** vector store.
3.  **Extraction & Routing**: A "One-Pass" LLM chain analyzes the document to:
    * Classify the request (Bug, Feature, Question).
    * Extract key metadata (Priority, Summary).
    * Determine the responsible team (Engineering, Product, Security, Support) using reasoning logic.
4.  **Retrieval (RAG)**: A separate chain retrieves relevant context to answer free-form user questions.



### Design Trade-offs & Decisions

This architecture prioritizes modularity, cost-efficiency, and developer experience. Here is the breakdown of the critical technical choices:

**1. Embeddings Strategy**

* **Selected:** **HuggingFace (Local)**
* **Alternative:** OpenAI / Cohere (API-based)
* **Why this choice:** **Cost & Privacy.** By running the embedding model locally (CPU/GPU), we eliminate per-token API costs and ensure that document vectors are generated without data leaving the machine. It also offers lower latency during the development and testing loops.

**2. Vector Database**

* **Selected:** **ChromaDB (Local)**
* **Alternative:** Pinecone / Weaviate (Cloud/Complex)
* **Why this choice:** **Simplicity.** ChromaDB requires zero external infrastructure setup or Docker containers to start. It persists data easily to a local folder (`./chroma_db`), making it ideal for a "clone-and-run" prototype.

**3. Orchestration Framework**

* **Selected:** **LangChain**
* **Alternative:** LlamaIndex / Raw API calls
* **Why this choice:** **Abstractions.** LangChain's modular design makes it significantly easier to implement the "Factory Pattern" for swapping LLM providers (OpenAI vs. Gemini). It also simplifies complex workflows like retries, chaining prompts, and parsing outputs.

**4. Data Validation**

* **Selected:** **Pydantic**
* **Alternative:** Regex / Simple JSON Mode
* **Why this choice:** **Robustness.** Pydantic strictly enforces the output schema. If the LLM generates a malformed response or a "string" where an "integer" is needed, Pydantic raises a validation error that we can automatically catch and correct (Self-Correction).

**5. Routing Logic**

* **Selected:** **Zero-Shot Prompting**
* **Alternative:** Train a separate Classification Model (BERT)
* **Why this choice:** **Efficiency.** We combine the extraction of ticket details and the routing decision into a single LLM call. This reduces token usage and latency compared to running a multi-step pipeline with separate classification models.




## 📂 Folder Structure


```text
QnA-RAG-Chatbot/
├── config.py              # Central configuration (Models, API Keys, Paths)
├── main.py                # Entry point (CLI Tool)
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (API Keys)
├── README.md              # Project documentation
├── sample_docs/           # Input documents folder
│   ├── doc1.txt           # (Generated automatically on first run)
│   ├── doc2.txt
│   └── doc3.txt
└── src/
    ├── __init__.py
    ├── models.py          # Pydantic Schemas (Ticket, ExtractionResult)
    ├── llm_factory.py     # Provider logic (OpenAI, Gemini, Groq, etc.)
    ├── vector_store.py    # RAG Logic (ChromaDB + HuggingFace)
    └── processor.py       # Core Logic (Prompt Engineering + Chains)

```


## 🚀 Instructions to Run


### Prerequisites

* Python 3.10+
* An API Key for your chosen LLM (OpenAI `OPENAI_API_KEY`, Gemini `GOOGLE_API_KEY`, or Groq `GROQ_API_KEY`).


### Step 1: Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/praful-wagh/QnA-RAG-Chatbot
cd QnA-RAG-Chatbot
pip install -r requirements.txt

```


### Step 2: Configuration

Create a `.env` file in the root directory:

```bash
# .env
# Choose your provider: openai, gemini, or groq
LLM_PROVIDER = "groq"

GROQ_MODEL = "openai/gpt-oss-120b"

# Add your keys (only the one you use is required)
OPENAI_API_KEY = "sk-proj-..."
GOOGLE_API_KEY = "AIzaSy..."
GROQ_API_KEY = "gsk_..."

```


### Step 3: Execution

Run the main application:

```bash
python main.py


```
* **First Run:** It will automatically create sample documents in `sample_docs/` and download the embedding model (approx. 80MB).
* **Processing:** It will analyze the documents and print the Extracted JSON tickets to the console.
* **Q&A:** It will drop you into an interactive mode to ask questions about the docs.
---


## 📊 Sample Inputs & Outputs


### Input: `doc3.txt`

> "Our security team noticed API keys are visible in browser logs. This could expose sensitive customer data. We also want audit logs for admin actions."


### Output (Console Log)

**1. Extraction & Routing Result:**

```json
{
  "title": "API Key Exposure in Browser Logs",
  "summary": "Security vulnerability where sensitive API keys are visible in client-side logs.",
  "type": "bug",
  "priority": "high",
  "affected_area": ["auth", "backend"],
  "confidence": 0.95,
  "assigned_team": "Security",
  "routing_reasoning": "The issue involves exposure of sensitive credentials (API Keys), which is a critical security vulnerability requiring immediate attention."
}

```

**2. RAG Q&A Session:**

> **User:** "Why is the security team concerned?"
> **AI:** "The security team is concerned because API keys are currently visible in browser logs, which could expose sensitive customer data to unauthorized parties."
