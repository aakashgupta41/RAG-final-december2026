# Advanced Agentic RAG Chatbot

An advanced Retrieval-Augmented Generation (RAG) chatbot built using **Python, LangChain, Astra DB, Hugging Face, and Qwen 3.8 27B**.

This project implements an advanced document question-answering pipeline that extracts information from PDF documents, processes text, tables, and visual content, and retrieves relevant information using multiple retrieval strategies.

It combines **Semantic Chunking, Hybrid Search, HyDE, Reciprocal Rank Fusion (RRF), Cross-Encoder Reranking, and Maximal Marginal Relevance (MMR)** to improve retrieval quality and generate context-aware answers with page-level citations.

The chatbot also supports conversational memory, allowing users to ask follow-up questions without repeating the complete context.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [System Architecture](#system-architecture)
4. [RAG Pipeline Explained](#rag-pipeline-explained)
5. [Technology Stack](#technology-stack)
6. [Project Structure](#project-structure)
7. [Installation and Setup](#installation-and-setup)
8. [Environment Configuration](#environment-configuration)
9. [Running the Project](#running-the-project)
10. [Example Questions](#example-questions)
11. [Troubleshooting](#troubleshooting)
12. [Future Improvements](#future-improvements)

---

## Project Overview

Traditional LLMs can generate responses based on their training data but do not automatically have access to the contents of a user's private documents.

This project addresses that limitation by implementing a RAG architecture.

Instead of relying entirely on the LLM's internal knowledge, the system retrieves relevant information from an external document collection and provides that information as context to the language model.

The project uses a sample annual report as its document source and demonstrates how a RAG system can process different types of PDF content, retrieve relevant information, and generate grounded responses.

### What makes this project different?

Rather than implementing a basic vector-search pipeline, this project combines multiple retrieval and ranking techniques:

- Semantic Chunking for context-aware document segmentation.
- Hybrid Retrieval combining vector search and lexical search.
- HyDE (Hypothetical Document Embeddings) for query expansion.
- Reciprocal Rank Fusion (RRF) for combining retrieval results.
- Cross-Encoder Reranking for relevance-based ranking.
- Maximal Marginal Relevance (MMR) for selecting diverse context.
- Conversational Memory for handling follow-up questions.

---

## Key Features

### 1. Advanced PDF Processing
- Extracts text directly from PDF documents using PyMuPDF.
- Extracts tables and converts them into structured Markdown.
- Uses Tesseract OCR for scanned pages and image-based text.
- Processes visual content and architecture diagrams using a vision-capable Qwen model.
- Maintains page-level metadata for source references.

### 2. Intelligent Document Chunking
- Semantic Chunking using embedding-based similarity.
- Recursive Character Text Splitting for controlling chunk size.
- Token-aware splitting using Hugging Face tokenizers.
- Separate processing for text, tables, and figures.
- Parent document storage for retrieving complete page context.

### 3. Advanced Hybrid Retrieval
- Vector search for semantic similarity.
- Lexical search for keyword-based matching.
- HyDE for generating hypothetical answer-like passages.
- RRF for combining multiple retrieval result lists.

### 4. Retrieval Optimization
- Cross-Encoder reranking to improve relevance.
- MMR to balance relevance and diversity.
- Multi-stage retrieval to reduce irrelevant context.

### 5. Context-Aware Answer Generation
- Qwen 3.8 27B through Groq.
- Context-grounded answer generation.
- Page-level citations such as `[Page 3]`.
- Explicit fallback when information is not found in the document.

### 6. Conversational Memory
- Maintains recent conversation history.
- Rewrites follow-up questions into standalone questions.
- Supports contextual queries such as "What about the previous year?"

---

## System Architecture

The overall architecture consists of three major stages:

1. Document Ingestion
2. Query Processing and Retrieval
3. Answer Generation

### High-Level Workflow

```text
                  DOCUMENT INGESTION
                          |
                          v
                    Input PDF File
                          |
                          v
                PyMuPDF - PDF Extraction
                          |
              +-----------+-----------+
              |           |           |
              v           v           v
            Text       Tables       Images
              |           |           |
              v           v           v
           Cleaning   Markdown      OCR /
                       Tables      Vision Model
              |           |           |
              +-----------+-----------+
                          |
                          v
                  Semantic Chunking
                          |
                          v
                Token-Aware Splitting
                          |
                          v
                  Generate Embeddings
                          |
                          v
                       Astra DB
                 (Vector + Lexical Index)
                          |
                          |
==================================================
                          |
                    QUERY PROCESSING
                          |
                          v
                    User Question
                          |
                          v
                  Query Rewriting
                   (Chat History)
                          |
                          v
                         HyDE
                          |
                          v
                  Hybrid Retrieval
                    /           \
                   v             v
              Vector Search   Lexical Search
                   \             /
                    \           /
                          v
                 Reciprocal Rank Fusion
                       (Top 20)
                          |
                          v
                  Cross-Encoder
                     Reranking
                       (Top 10)
                          |
                          v
                  Maximal Marginal
                    Relevance
                     (Top 5)
                          |
                          v
                  Parent Context
                     Retrieval
                          |
==================================================
                          |
                    ANSWER GENERATION
                          |
                          v
                   Retrieved Context
                          |
                          v
                    Qwen 3.8 27B
                     (Groq API)
                          |
                          v
                 Context-Grounded Answer
                          |
                          v
                 Page-Level Citations
                          |
                          v
                  Update Chat History
```

---

## RAG Pipeline Explained

### Stage 1: Document Ingestion

Notebook: `01_document_ingestion.ipynb`

This stage prepares the source documents for retrieval.

**1. PDF Extraction**

PyMuPDF is used to extract text from PDF pages and preserve page-level metadata.

**2. Table Extraction**

Tables are extracted using PyMuPDF and converted into Markdown format to maintain their rows and columns.

**3. OCR Processing**

Tesseract OCR extracts text from image-based content and scanned pages.

The pipeline also processes images embedded within PDF pages to extract useful textual information.

**4. Visual Content Understanding**

A vision-capable Qwen model processes selected PDF figures and diagrams to generate textual descriptions.

This allows visual information to become searchable through the retrieval pipeline.

**5. Document Cleaning**

Removes unnecessary headers, normalizes text, and cleans extracted content.

**6. Semantic Chunking**

Uses LangChain's `SemanticChunker` to divide documents based on semantic changes rather than relying only on fixed character lengths.

**7. Token-Aware Splitting**

Recursive Character Text Splitting and Hugging Face tokenization are used to control chunk sizes.

**8. Parent Document Storage**

The original page-level content is stored separately in `data/parents.json`.

This allows the system to retrieve the complete page content after identifying relevant smaller chunks.

**9. Embedding Generation**

Uses:

`BAAI/bge-small-en-v1.5`

Each document chunk is converted into a 384-dimensional embedding.

**10. Vector Database Storage**

The generated embeddings, text content, and metadata are stored in Astra DB.

The collection used in this project is:

`qevrathyn_minilm`

The database supports both vector and lexical retrieval.

---

### Stage 2: Query Processing and Retrieval

Notebook: `02_query_processing.ipynb`

This stage identifies the most relevant document chunks for the user's question.

**1. Query Embedding**

The user question is converted into a vector using the same embedding model used during document ingestion.

**2. HyDE (Hypothetical Document Embeddings)**

A hypothetical passage that could answer the user's question is generated using the LLM.

Both the original query and hypothetical passage are used during vector retrieval.

This helps bridge the vocabulary gap between the user's question and the document content.

**3. Hybrid Retrieval**

Two retrieval methods are executed:

- Vector Search: Retrieves semantically similar chunks using embeddings.
- Lexical Search: Retrieves keyword-relevant chunks using Astra DB's lexical search.

This combination helps retrieve relevant content even when the query uses different wording from the original document.

**4. Reciprocal Rank Fusion (RRF)**

RRF combines the ranked results from multiple retrieval methods.

Instead of directly comparing scores from different retrieval systems, it combines their ranking positions.

Formula:

```text
RRF Score(d) = Σ 1 / (k + rank(d))
```

Where:

- `d` = Document
- `k` = Ranking constant (60 in this project)
- `rank(d)` = Position of the document in a retrieval result list

The top 20 candidates are retained after fusion.

**5. Cross-Encoder Reranking**

A Cross-Encoder evaluates the relationship between the original question and each retrieved document.

Model:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

Unlike bi-encoder retrieval, the Cross-Encoder processes the question and document together to calculate a relevance score.

The top 10 documents are retained.

**6. Maximal Marginal Relevance (MMR)**

MMR selects relevant documents while reducing redundancy.

It balances:

- Relevance to the original question.
- Diversity among the selected documents.

The final 5 chunks are selected for context construction.

---

### Stage 3: Answer Generation

Notebook: `03_answer_generation.ipynb`

This stage generates the final response using the retrieved information.

**1. Conversation History**

The chatbot maintains recent human and AI messages.

**2. Query Rewriting**

Follow-up questions are rewritten using the previous conversation history.

For example:

```text
Question 1:
What was the net profit in FY 2025-26?

Question 2:
And how much was it the year before?
```

The second question is rewritten as:

```text
What was the net profit in FY 2024-25?
```

This makes the follow-up question easier to process through the retrieval pipeline.

**3. Parent Context Retrieval**

Instead of passing only small chunks to the LLM, the system retrieves the corresponding complete page content using `parents.json`.

This helps preserve surrounding information and improves answer context.

**4. Answer Generation**

The retrieved context is passed to:

`Qwen 3.8 27B`

The model is accessed through Groq using LangChain's `ChatGroq`.

The prompt instructs the model to:

- Answer only using the retrieved context.
- Include page-level references.
- Avoid inventing unsupported information.
- Return "Not found in the document." when the answer is unavailable.

**5. Final Response**

The chatbot generates an answer with page references and updates its conversation history for subsequent questions.

---

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Development Environment | Jupyter Notebook |
| LLM Framework | LangChain |
| LLM | Qwen 3.8 27B |
| LLM Provider | Groq |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Vector Database | DataStax Astra DB |
| Embedding Library | Hugging Face |
| Semantic Chunking | LangChain SemanticChunker |
| Text Splitting | RecursiveCharacterTextSplitter |
| PDF Processing | PyMuPDF |
| OCR | Tesseract OCR |
| Vision Processing | Qwen via Groq |
| Reranking | Cross-Encoder |
| Retrieval Optimization | RRF and MMR |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |

---

## Project Structure

```text
RAG-final-december2026/
│
├── data/
│   ├── annual_report_2026.pdf
│   └── parents.json
│
├── 01_document_ingestion.ipynb
│
├── 02_query_processing.ipynb
│
├── 03_answer_generation.ipynb
│
├── requirements.txt
│
├── pyproject.toml
│
├── uv.lock
│
├── .gitignore
│
└── README.md
```

**Notebook descriptions:**

| File | Responsibility |
|---|---|
| `01_document_ingestion.ipynb` | PDF extraction, OCR, chunking, embeddings and Astra DB storage |
| `02_query_processing.ipynb` | HyDE, hybrid search, RRF, reranking and MMR |
| `03_answer_generation.ipynb` | Conversational memory, context construction and answer generation |
| `data/parents.json` | Stores original page-level document content |
| `requirements.txt` | Python dependencies |

Note: `parents.json` is generated during document ingestion. The PDF must also be available locally before running the ingestion notebook.

---

## Installation and Setup

Follow these steps to run the project on your local machine.

### Prerequisites

Make sure you have the following installed:

- Python 3.12
- Git
- Jupyter Notebook or VS Code with the Jupyter extension
- Tesseract OCR
- Astra DB account
- Groq API key

### Step 1: Clone the Repository

```bash
git clone https://github.com/aakashgupta41/RAG-final-december2026.git
```

Navigate into the project directory:

```bash
cd RAG-final-december2026
```

### Step 2: Create a Virtual Environment

Using Python:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### Step 3: Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Step 4: Install Tesseract OCR

Tesseract is required for extracting text from scanned PDF pages and images.

**Windows:**

Download and install Tesseract OCR:

https://github.com/UB-Mannheim/tesseract/wiki

After installation, verify it:

```powershell
tesseract --version
```

If Windows cannot recognize the command, add the Tesseract installation directory to your system PATH.

The ingestion notebook currently contains a Windows-specific Tesseract executable path. Update `pytesseract.pytesseract.tesseract_cmd` if your installation uses a different location.

### Step 5: Configure Astra DB

Create an Astra DB database and obtain:

- Application Token
- API Endpoint

Create a collection named:

`qevrathyn_minilm`

The ingestion notebook configures the collection with 384-dimensional vectors, cosine similarity, and lexical indexing.

### Step 6: Configure Groq

Create a Groq API key from:

https://console.groq.com/keys

The project uses the Qwen model through Groq.

Model:

`qwen/qwen3.8-27b`

### Step 7: Configure Environment Variables

Create a `.env` file in the root directory:

```env
ASTRA_DB_APPLICATION_TOKEN=your_astra_application_token
ASTRA_DB_API_ENDPOINT=your_astra_database_api_endpoint
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder values with your actual credentials.

**Important:** Never upload your `.env` file or expose API tokens in your public repository.

---

## Running the Project

Run the notebooks in the following order.

### 1. Document Ingestion

Open:

`01_document_ingestion.ipynb`

This notebook performs:

- PDF extraction.
- Text and table processing.
- OCR and visual content extraction.
- Semantic chunking.
- Embedding generation.
- Astra DB collection creation and storage.

Execute the notebook cells in order.

After successful execution, the document chunks should be stored in Astra DB and `data/parents.json` should be generated.

### 2. Query Processing

Open:

`02_query_processing.ipynb`

This notebook initializes the embedding model, LLM, and Astra DB connection.

It performs:

- HyDE query generation.
- Vector retrieval.
- Lexical retrieval.
- Reciprocal Rank Fusion.
- Cross-Encoder reranking.
- MMR-based selection.

Execute all cells to initialize the retrieval pipeline.

### 3. Answer Generation

Open:

`03_answer_generation.ipynb`

This notebook loads the query-processing pipeline and initializes conversational memory.

It combines the retrieval results with the parent document context and generates answers through Qwen.

Use the `ask()` function to ask questions:

```python
ask("What was the net profit in FY 2025-26?")
```

Follow-up question:

```python
ask("And how much was it the year before?")
```

The chatbot will use conversation history to rewrite the follow-up question before retrieval.

### Important Execution Notes

- Execute the notebooks in the specified order.
- Keep all notebooks in the same project directory.
- Make sure the PDF path is correct.
- Ensure `parents.json` exists before running the query-processing notebook.
- Use the same embedding model for ingestion and query processing.
- Ensure your Astra DB collection exists and contains the document embeddings.
- If you change the source document, rerun document ingestion before querying.
- Avoid running the ingestion notebook repeatedly against a database containing data you want to preserve, because the current implementation clears the target collection before inserting the new chunks.

---

## Example Questions

The project uses a sample annual report for testing.

Try asking:

**Financial Information**

```text
What was the net profit in FY 2025-26?
```

**Follow-up Questions**

```text
And how much was it the year before?
```

**Business Performance**

```text
What were the company's major revenue-generating segments?
```

**Employee Information**

```text
Which department had the highest number of employees?
```

**Out-of-Context Questions**

```text
What was the sample size of the satisfaction survey?
```

If the requested information is not available in the retrieved document context, the chatbot is instructed to respond:

```text
Not found in the document.
```

---

## Troubleshooting

| Issue | Possible Solution |
|---|---|
| ModuleNotFoundError | Activate the correct virtual environment and install requirements |
| Astra DB connection error | Verify the API endpoint and application token |
| Groq authentication error | Verify your Groq API key in `.env` |
| Tesseract not recognized | Add Tesseract to Windows PATH |
| PDF not found | Verify the PDF filename and path |
| Missing parents.json | Execute the document ingestion notebook first |
| Embedding dimension mismatch | Use the same embedding model and dimension during ingestion and retrieval |
| Model access or rate-limit error | Check Groq model availability and API limits |

---

## Future Improvements

Potential improvements to extend the project:

- Build an interactive chatbot interface using Streamlit.
- Support multiple PDF documents and document collections.
- Add LangGraph for more structured agentic workflows.
- Implement document-level filtering and metadata-based retrieval.
- Add authentication and user-specific document storage.
- Introduce evaluation using RAGAS.
- Add streaming responses.
- Improve retrieval through adaptive search and query routing.

---

## Learning Outcomes

This project demonstrates practical implementation of advanced RAG concepts, including:

- End-to-end RAG architecture.
- PDF parsing and OCR.
- Semantic and token-aware chunking.
- Embedding generation and vector databases.
- Hybrid information retrieval.
- Query expansion using HyDE.
- Reciprocal Rank Fusion.
- Cross-Encoder reranking.
- Maximal Marginal Relevance.
- Parent document retrieval.
- Conversational memory.
- Context-grounded LLM responses.

---

## Author

**Aakash Gupta**

Python Developer | Generative AI & LLM Development

GitHub: https://github.com/aakashgupta41

---

If you find this project useful, consider giving the repository a ⭐.

Contributions, suggestions, and feedback are welcome!
