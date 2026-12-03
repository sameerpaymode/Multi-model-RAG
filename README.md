# Multi-Model RAG Pipeline using ChromaDB

A multimodal, multi-model Retrieval-Augmented Generation (RAG) pipeline built using **Python, LangChain, ChromaDB, and SQLite**. The system processes unstructured documents and images, generates embeddings, stores vector representations in ChromaDB, and uses a MultiVector Retriever to retrieve relevant information.

## 🚀 Project Overview

This project implements a RAG architecture capable of handling unstructured data, including text-based documents and images.

It uses different models for document processing, embedding generation, image processing, and response generation, allowing flexibility in handling multiple data types.

The architecture combines:
- **ChromaDB:** Vector database for storing and retrieving document embeddings.
- **LangChain:** Framework for building the RAG pipeline and managing retrievers.
- **MultiVectorRetriever:** Retrieves relevant parent documents using multiple child-vector representations.
- **Unstructured:** Document parsing and extraction from unstructured files.
- **SQLite:** Local storage for managing and storing image data.
- **Python:** Core development language.

## 🏗️ Architecture

The pipeline consists of two major components:

### 1. Data Ingestion Pipeline

The ingestion pipeline processes unstructured documents and images before storing them.

**Document Processing:**
1. Upload unstructured documents.
2. Extract content using Unstructured.
3. Clean and preprocess extracted content.
4. Split documents into smaller chunks.
5. Generate embeddings using the embedding model.
6. Store vector embeddings in ChromaDB.
7. Maintain parent-child document relationships for MultiVectorRetriever.

**Image Processing:**
1. Extract or identify images from input documents.
2. Store image data in a local SQLite database.
3. Generate image representations or descriptions using the relevant model.
4. Generate embeddings for image-related content.
5. Store searchable image representations in ChromaDB.
6. Maintain references between vector records and locally stored images.

### 2. Retrieval and Generation Pipeline

The retrieval pipeline uses MultiVectorRetriever to find relevant information.

1. Accept a user query.
2. Generate query embeddings.
3. Search relevant vectors in ChromaDB.
4. Retrieve associated parent documents using MultiVectorRetriever.
5. Retrieve relevant image references from local SQLite storage when required.
6. Pass retrieved context to the configured LLM.
7. Generate a context-aware response.

## 🧠 MultiVector Retriever

The project uses LangChain's MultiVectorRetriever to improve retrieval performance.

Instead of relying on a single vector representation for an entire document, multiple child representations can be generated and associated with a parent document.

**How it works:**

- **Parent Documents:** Store the original document content.
- **Child Documents:** Store smaller chunks or alternative representations.
- **Vector Database:** Stores child embeddings in ChromaDB.
- **Document Store:** Maintains parent documents and their relationships.

**Advantages:**
- Improved retrieval granularity.
- Better handling of large documents.
- Multiple representations of the same document.
- Retrieval of complete parent documents using relevant child chunks.

## 🗄️ Storage Architecture

| Component | Technology | Purpose |
|---|---|---|
| Vector Database | ChromaDB | Stores and searches embeddings |
| Document Processing | Unstructured | Extracts content from unstructured files |
| Retrieval Framework | LangChain | Manages retrievers and RAG workflows |
| Image Storage | SQLite | Stores image data locally |
| Embedding Models | Configurable embedding models | Converts content into vector representations |
| Generation Models | Configurable LLMs | Generates responses from retrieved context |
| Programming Language | Python | Core application development |

### Storage Design

**ChromaDB**
- Stores document and image-related embeddings.
- Supports similarity-based vector retrieval.
- Maintains metadata and document identifiers.

**SQLite**
- Provides local persistent storage.
- Stores image data and associated metadata.
- Allows image retrieval through stored identifiers.

## 🛠️ Technology Stack

| Technology | Usage |
|---|---|
| Python | Backend development |
| LangChain | RAG orchestration |
| ChromaDB | Vector database |
| SQLite | Local image storage |
| Unstructured | Document extraction |
| MultiVectorRetriever | Advanced document retrieval |
| Embedding Models | Vector generation |
| LLMs | Contextual response generation |

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd Multi-Model-RAG
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**
```powershell
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file and configure the required model credentials and settings.

```env
LLM_API_KEY=your_api_key
EMBEDDING_MODEL=your_embedding_model
LLM_MODEL=your_llm_model
CHROMA_DB_PATH=./chroma_db
SQLITE_DB_PATH=./storage/images.db
```

Use the actual environment variable names supported by your implementation.

### 5. Run the Application

```bash
python main.py
```

## 🔄 End-to-End Workflow

```text
        Input Documents / Images
                  |
                  v
          Data Ingestion
                  |
          +-------+-------+
          |               |
          v               v
     Document          Image
     Processing       Processing
          |               |
          v               v
     Chunking         SQLite Storage
          |
          v
     Embedding Generation
          |
          v
        ChromaDB
          |
          v
     MultiVectorRetriever
          |
          v
     Retrieve Relevant Context
          |
          v
       LLM Generation
          |
          v
      Final Response
```

## ✨ Key Features

- **Multi-Model Architecture:** Supports configurable models for embedding, image processing, and text generation.
- **Multimodal Data Handling:** Designed to work with unstructured text and image data.
- **Vector Search:** Uses ChromaDB for semantic similarity search.
- **MultiVector Retrieval:** Uses multiple vector representations to improve document retrieval.
- **Local Image Storage:** Uses SQLite for persistent local image storage.
- **Modular Pipeline:** Separates ingestion, embedding, retrieval, and generation components.
- **Persistent Storage:** Maintains vector data and image data across application sessions.

## 🎯 Potential Use Cases

- Multimodal document question-answering systems.
- Enterprise knowledge-base assistants.
- Research paper analysis.
- Document and image search systems.
- Technical documentation assistants.
- Business document intelligence.

## 📌 Future Improvements

- Add OCR support for image-based documents.
- Implement metadata filtering.
- Add hybrid search (keyword + vector search).
- Implement reranking for improved retrieval accuracy.
- Add evaluation metrics for retrieval quality.
- Introduce API integration using FastAPI.
- Add support for additional vector databases and embedding models.

## 👨‍💻 Author

**Sameer Paymode**

AI Engineer | Generative AI | RAG | LLMs | AI Agents

---

*Built using Python, LangChain, ChromaDB, and SQLite.*