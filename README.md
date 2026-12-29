# Farm RAG Assistant

A retrieval-augmented generation (RAG) assistant that answers plain-language
questions about New Zealand dairy farming from a small built-in knowledge base
and **cites the guide document and chunk behind every answer**.

It is the companion knowledge engine for the **Farm Leak Detector** demo app:
the same guides and the same retrieval approach (chunking → TF-IDF embeddings →
vector store → top-k retrieval → cited extractive answers) are ported to
TypeScript inside that app, so the farmer's assistant answers from the farm's
numbers *and* from these guides.

The knowledge base is 12 original, plain-English guides written for this
project — grass cover and grazing, feed budgeting in plain numbers, why milk
drops after grazing, trough and water checks, heat stress, reading a milk gap,
supplementary feed, soil moisture and rain, mastitis warning signs (signs only,
always "call your vet" — never treatment advice), fences and races, seasonal
calving, and keeping records. No text is copied from DairyNZ or any other
source.

## How it works

```
knowledge_base/*.md
        |
   chunking (paragraph/sentence boundaries, ~700 chars, with overlap)
        |
   embeddings  --->  vector store  --->  top-k retrieval
        |                                  |
        +---------->  answer composition <-+
                     (extractive by default,
                      optional LLM generation)
```

1. **Chunking** (`app/chunking.py`) — documents are split on paragraph and
   sentence boundaries into chunks of about 700 characters, with the tail of
   each chunk repeated at the start of the next so context is not lost.
2. **Embeddings** (`app/embeddings.py`) — two backends behind one interface,
   auto-selected at runtime:
   - `sentence-transformers` (`all-MiniLM-L6-v2`) when installed and loadable;
   - a dependency-light **TF-IDF embedder** (NumPy) that always works offline.
3. **Vector store** (`app/store.py`) — FAISS inner-product index when FAISS is
   installed, otherwise a NumPy cosine store. Vectors are L2-normalised, so
   inner product equals cosine similarity.
4. **Answering** (`app/rag.py`) — **extractive by default**: retrieve top-k
   chunks, pick the sentences that best match the question, and return them
   with citations like `[04-trough-and-water-checks.md, chunk 1]`. No API key
   and no internet needed. Nothing is invented — every sentence in an answer
   comes from a guide.

### Optional: generative answers

```bash
export OPENAI_API_KEY=...        # or ANTHROPIC_API_KEY
export FARM_RAG_LLM=openai       # or: anthropic
```

The model receives only the retrieved passages and is told to answer from
them alone, in short plain words, and never to give treatment advice. Any API
failure falls back to extractive mode automatically.

## Run it

```bash
pip install -r requirements.txt          # numpy only, for the offline path
pip install -r requirements-optional.txt # FAISS / transformers / FastAPI / tests

python -m app "How do I check the water trough flow?"
python eval/run_eval.py                  # retrieval evaluation
python -m pytest tests/ -q               # test suite
uvicorn app.api:app --reload             # POST /ask  {"question": "..."}
```

Force the offline path with `FARM_RAG_EMBEDDER=tfidf`.

## Evaluation

`eval/eval_questions.json` holds 24 questions, two per guide. The target is
that **every question finds its guide in the top-4 retrieved chunks**:

```
Retrieval eval: 24/24 questions found their guide in top-4
```

Verified with the TF-IDF + FAISS path. Tests: 12 passing (chunking, retrieval,
citations, and the full eval as a smoke test).

## Honest limits

- The guides are short, general, and written for a demo. They are not a
  substitute for a vet, a farm consultant, or DairyNZ's full resources.
- The mastitis guide lists warning signs only and always directs the farmer
  to a vet. The assistant never gives treatment or medicine advice.
