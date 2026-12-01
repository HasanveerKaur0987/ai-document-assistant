# AI Document Assistant

A retrieval-augmented generation (RAG) application for asking questions about PDF documents. Every answer cites the file and page it came from, and the app replies "not found" when the documents do not contain the answer.

**Live demo:** https://ai-document-assistant-ra.streamlit.app
**Demo video:** VIDEO_LINK

![App screenshot](docs/SCREENSHOT_FILE_NAME.png)

## Highlights

- **98.5% accuracy on evaluation:** 67 of 68 test questions answered correctly, including 10 questions with no answer in the documents
- **Measured retrieval improvement:** a cross-encoder reranker raised "correct page ranked first" from 71% to 86%
- **Grounded and verifiable:** every answer is linked to its source file, page, and text
- **Deployed and tested:** live on Streamlit Community Cloud, with unit tests and a custom evaluation script

## Features

- **Cited answers:** each answer shows the source file, page, and supporting text
- **Grounded responses:** returns "not found" instead of inventing an answer
- **Hybrid retrieval with reranking:** combines vector and keyword search, then reranks results with a cross-encoder
- **Follow-up questions:** rewrites follow-ups using chat history so they can be searched on their own
- **Multiple documents:** search across all uploaded PDFs or a single selected one
- **Streaming output:** answers are displayed as they are generated
- **Edge case handling:** duplicate uploads are ignored, and scanned or image-only PDFs show a clear message

## How It Works

```mermaid
flowchart LR
    Q[Question] --> R[Rewrite follow-ups]
    R --> V[Vector search: ChromaDB]
    R --> K[Keyword search: BM25]
    V --> F[Reciprocal Rank Fusion]
    K --> F
    F --> C[Cross-encoder reranker]
    C --> L[OpenAI LLM]
    L --> A[Answer with citations]
```

1. **Ingestion:** PDFs are split into chunks, embedded with a local sentence-transformers model, and stored in ChromaDB. Re-uploading a file does not create duplicates.
2. **Retrieval:** the question is searched two ways, by meaning (vector search) and by exact words (BM25). The two result lists are merged with Reciprocal Rank Fusion.
3. **Reranking:** a cross-encoder scores each question-chunk pair and keeps the most relevant chunks.
4. **Generation:** the LLM answers using only the retrieved text and cites its sources, or replies "not found".

## Evaluation

The app was evaluated with a custom script on 68 questions across two PDFs, including 10 questions with no answer in the documents.

| Test | Result |
|---|---|
| 6-page handbook | 35/35 correct |
| 28-page manual | 32/33 correct |
| Correct page ranked first (manual) | 71% with vector search alone, 86% with reranker |

The single miss was a question using the word "blackout" where the document used "outage".

## Key Findings

- The cross-encoder reranker produced the largest improvement in retrieval accuracy (71% to 86%).
- Hybrid search did not improve results on these test documents.
- Similarity score cutoffs could not reliably separate answerable from unanswerable questions, so the final "not found" decision is made by the LLM.

## Engineering Decisions

- **Local embedding and reranking models:** both run on CPU at no cost, so the only paid API call is the final answer.
- **Measured, not assumed:** each retrieval change was tested against the evaluation set before being kept.
- **Secrets handling:** the API key is read from a `.env` file locally and from Streamlit Secrets in deployment, and is never committed to the repository.
- **Offline tests:** unit tests do not call the OpenAI API, so they run quickly and at no cost.

## Tech Stack

| Component | Technology |
|---|---|
| Interface | Streamlit |
| PDF loading and chunking | LangChain |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector database | ChromaDB |
| Keyword search | BM25 (rank_bm25) |
| Reranker | cross-encoder (ms-marco-MiniLM-L-6-v2) |
| Language model | OpenAI |
| Testing | pytest, custom evaluation script |
| Deployment | Streamlit Community Cloud |

## Testing

Unit tests cover duplicate uploads, document deletion, empty databases, keyword tokenization, result merging, and chunk size limits.

```bash
pytest
```

## Running Locally

```bash
git clone https://github.com/HasanveerKaur0987/ai-document-assistant.git
cd ai-document-assistant
pip install -r requirements.txt
echo "OPENAI_API_KEY=your-key-here" > .env
streamlit run src/app.py
```

## Project Structure

```
src/              application code
tests/            unit tests
data/documents/   sample PDFs
docs/             documentation and screenshots
```

## Limitations and Future Work

- Questions that use different wording than the document (e.g. "blackout" vs. "outage") can be missed. A possible fix is searching with several rephrasings of the question.
- Scanned PDFs are not supported. Adding OCR would address this.
- The live demo does not keep uploaded files after the app restarts.

## Author

**Hasanveer Kaur**, Computer Science, University of Calgary
GitHub: [HasanveerKaur0987](https://github.com/HasanveerKaur0987)
