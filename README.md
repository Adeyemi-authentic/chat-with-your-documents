# Chat With Your Documents -- a grounded RAG with citations and refusal

A conversational question-answering system over a document corpus (an IT
helpdesk knowledge base) that does three things most demo RAGs skip:

1. **Answers only from the documents**, with **verifiable citations** -- every
   claim links to the exact span of the source it rests on, copied mechanically
   by the model API, not typed by the model (so it cannot be faked).
2. **Refuses cleanly** when the documents do not cover the question, instead of
   inventing a plausible-sounding answer.
3. **Holds a multi-turn conversation** -- an elliptical follow-up like *"what if
   that doesn't fix it?"* is rewritten into a standalone search query before
   retrieval, so context is not lost between turns.

It is built **framework-free** (Anthropic SDK + a hand-wired retrieval engine)
so every mechanism -- chunking, hybrid retrieval, reranking, the confidence
gate, citations -- is explicit and tunable. And it is **measured**: see Results.

## Pipeline

```
user turn (+ conversation history)
   |
   v  CONTEXTUALIZE          rewrite an elliptical follow-up into a
   |                         standalone query using the chat history
standalone query
   |
   v  RETRIEVE + RERANK      hybrid (dense + BM25, fused by RRF) -> top-10,
   |                         then a cross-encoder reranker -> top-5
top-5 passages (+ rerank scores)
   |
   v  CONFIDENCE GATE        if the #1 passage scores below threshold,
   |                         REFUSE here -- no generation call, no cost
   |
   +--(below threshold)----> grounded refusal ("I don't know ...")
   |
   v  GENERATE w/ CITATIONS  each passage is a citable `document` block;
   |                         the API attaches the exact span behind each claim
   v
answer with inline [n] markers + verified-span sources
   |
   v  COVERAGE CHECK         fraction of the answer backed by a citation;
                             flagged only when it CLAIMS to answer yet cites little
```

**Defense in depth.** No single guard is trusted alone:

- the **gate** is a cheap, hard pre-filter for obvious out-of-scope questions;
- the **prompt** ("answer only from the documents, else say I don't know") is the
  soft backstop for anything the gate lets through;
- **citations** make whatever survives auditable -- a reader can check every claim.

A single rerank-score threshold is blunt (scores are uncalibrated and the
in/out-of-scope bands can overlap), which is exactly why it is one layer of
three, not the whole defense.

## Results

`evaluate.py` scores the three behaviours that matter, on a labelled set of
**answerable** and **unanswerable** questions (questions phrased without copying
the document wording).

| metric                              | result        |
|-------------------------------------|---------------|
| answer correctness (answerable)     | **6/6 = 100%** |
| citation accuracy (verified spans)  | **18/18 = 100%** |
| refusal accuracy (unanswerable)     | **5/5 = 100%** |
| false refusals (answerable refused) | 0/6           |

**Reading the numbers honestly:**

- **Answer correctness** = answered (did not refuse) *and* the answer contains
  the known-correct fact (a gold substring only the right answer would mention).
- **Citation accuracy** = every cited span is a genuine substring of the
  document it is attributed to. This is ~100% *by construction* -- native
  Citations copies the span from the source, so the model cannot fabricate one.
  That is the whole point: the answer is auditable, not taken on trust. (A RAG
  that asks the model to type `[1]` markers itself would fail this check.)
- **Refusal accuracy** = the unanswerable questions were declined, not answered.
  All five were caught by the gate alone (top score 0.385-0.531, below the 0.55
  threshold) so no generation call was spent. Note "what is the capital of
  France" scored **0.531** -- only 0.02 under the gate. That thin margin is why
  the prompt-based refusal is kept as a backstop; a single threshold is not safe
  to ship on its own.

This is a deterministic gold-substring + structural eval -- cheap, repeatable,
and honest about its limits. Full LLM-as-judge scoring of answer *quality* is a
later step.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env        # then add your ANTHROPIC_API_KEY and VOYAGE_API_KEY
python engine.py build      # chunk + embed + store docs/ into a local index (once)
```

Get keys at console.anthropic.com (Claude) and voyageai.com (embeddings +
reranker; the free tier is enough to run this).

## Run

```bash
python chat.py              # interactive chat; type 'exit' to quit
python chat.py --demo       # scripted demo: in-scope, multi-turn follow-up, refusal
python evaluate.py          # answer correctness + citation + refusal accuracy
```

`evaluate.py` caches each question's result to `eval_cache.json`, so a re-run
resumes instead of re-spending API calls (Voyage's free tier is rate-limited and
occasionally drops connections; the client retries both). Delete the cache to
re-evaluate from scratch.

## Stack

Claude (`claude-haiku-4-5`) for generation with native Citations · Voyage AI
(`voyage-3.5-lite` embeddings + `rerank-2-lite` cross-encoder) · Qdrant (local
on-disk vector store) · rank-bm25 (keyword index). No LLM framework -- the
pieces are wired by hand so the RAG mechanics are explicit.

## Files

- `chat.py` -- the conversational pipeline: contextualize, gate, generate with
  citations, render. Entry point.
- `evaluate.py` -- the eval set and the three accuracy metrics.
- `contextualize.py` -- rewrites an elliptical follow-up into a standalone query.
- `engine.py` -- the `RetrievalEngine`: chunk, embed, store, hybrid retrieve, rerank.
- `voyage_client.py` -- minimal Voyage REST client with backoff on rate limits
  and transient connection drops.
- `docs/` -- the helpdesk corpus (6 documents).
