# 📄 AI Document Assistant

Chat with your PDFs. Every answer shows the page it came from, and the app says **"not found"** instead of making things up.

**Live demo:** LIVE_LINK_HERE

![App screenshot](docs/screenshot.png)

## Highlights

- **Hybrid search + reranker:** meaning-based and keyword search, merged and reranked with a cross-encoder
- **Answers with sources:** file, page and the exact text used
- **Follow-up questions:** "How do I fix it?" is rewritten using the chat history
- **No made-up answers:** got all 10 questions that have no answer right
- **Tested on 68 questions** across two documents, with every design choice measured

## Results

| | 6-page handbook | 28-page manual |
|---|:---:|:---:|
| **Full app correct** (search + AI) | **35/35 (100%)** | **32/33 (97%)** |
| Right page ranked first: vector search only | 97% | 71% |
| Right page ranked first: **with reranker** | **100%** | **86%** |

## How it works

```mermaid
flowchart LR
    Q[Question] --> R[Rewrite follow-up]
    R --> V[Vector search]
    R --> K[Keyword search]
    V --> M[Merge + rerank]
    K --> M
    M --> L[LLM answers from top 5 chunks<br/>or says &quot;not found&quot;]
```

## What I learned

1. **The reranker mattered most.** It raised "right page first" from 71% to 86% on the 28-page manual.
2. **A relevance score can't decide "not found".** One question with no answer scored *higher* than real ones. So the cutoff is kept low, and the LLM makes the final call.
3. **Small test documents hide problems.** Every setup scored about 100% on 6 pages, so I built a harder 28-page manual to see what each part really does.
4. **Hybrid search didn't help here.** Vector search already found exact codes like `E142`, and keyword search sometimes pushed the right page down.

<details>
<summary><b>Full evaluation</b></summary>

Both test PDFs are made up and included in `data/documents/`. The search tests look at 5 chunks per question.

**28-page manual**

| Setup | Right page first | Right page in top 5 | MRR |
|---|:---:|:---:|:---:|
| Vector only | 20/28 (71%) | 28/28 | 0.84 |
| Vector + reranker | **24/28 (86%)** | 27/28 | **0.90** |
| Hybrid + reranker (final) | **24/28 (86%)** | 26/28 | 0.88 |

The one full-app miss: "What happens to my house when there is a blackout?" The PDF says "outage", so the app answered "not found".

**Limits:** the documents are clean and made up, the cutoff was tuned on these questions, and the full-app test checks answer vs. "not found", not the exact wording.

```bash
cd src
python evaluate.py homecell_manual.pdf --questions eval_questions_big.json --llm
```

</details>

<details>
<summary><b>Run it locally</b></summary>

```bash
git clone https://github.com/HasanveerKaur0987/ai-document-assistant.git
cd ai-document-assistant
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=your-key-here" > .env

cd src
streamlit run app.py     # models download on first run (~100 MB)
pytest                   # unit tests, no API calls
```

</details>

## Tech

Python · Streamlit · LangChain · ChromaDB · sentence-transformers (`all-MiniLM-L6-v2`, `ms-marco` cross-encoder) · BM25 · OpenAI · pytest
