# SourceBot

SourceBot scrapes content from a website, cleans and chunks the text, generates embeddings, stores them in a vector database, and provides a RAG (Retrieval-Augmented Generation) chatbot interface.

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/SourceBot.git
cd SourceBot
```

### 2. Create and activate a virtual environment

python3 -m venv .venv
source .venv/bin/activate   # Mac/Linux
.venv\Scripts\activate      # Windows

```bash
python3 -m venv .venv
source .venv/bin/activate   # Mac/Linux
.venv\Scripts\activate      # Windows
```


### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

Create a .env file in the project root with your credentials:

```bash

GCP_PROJECT_ID=your-project-id
GCP_LOCATION=us-central1
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service_account.json
GCS_BUCKET_NAME=your-bucket-name
GOOGLE_API_KEY=your-google-api-key
VERTEX_EMBEDDING_MODEL=text-embedding-005
USE_VERTEX=true
```

### 5. Run the pipeline

1. Scrape data
```bash
python src/scrape.py
```

2. Prepare data (clean & chunk)
```bash
python src/prepare_data.py
```

3. Generate embeddings & store in ChromaDB
```bash
python src/create_embeddings.py
```

4. Start the chatbot app
```bash
streamlit run src/app.py
```

### Project Structure

```bash
SourceBot/
├── data/
│   ├── chroma_db/               # Vector DB storage
│   ├── chroma_db_sectioned/     # Sectioned DB
│   ├── chunks.jsonl             # Processed chunks
│   └── chunks_sectioned.jsonl   # Sectioned chunks
├── src/
│   ├── app.py                   # Streamlit chatbot app
│   ├── scrape.py                # Scraper to extract raw text
│   ├── prepare_data.py          # Data cleaning & chunking
│   ├── create_embeddings.py     # Embedding generation & storage
│   ├── rag_chatbot.py           # RAG chatbot logic
│   └── gcs_loader.py            # GCS integration (upload/download)
├── .env                         # Environment variables (not committed)
├── requirements.txt             # Python dependencies
├── .gitignore                   # Ignored files & folders
├── LICENSE
└── README.md

```


### Tech Stack
- LangChain (core, community, chroma, Google integrations)
- ChromaDB for vector storage
- BeautifulSoup (bs4) for scraping
- SpaCy for text processing
- Streamlit for the chatbot UI
- Google Cloud (Vertex AI, GCS) for embeddings and storage