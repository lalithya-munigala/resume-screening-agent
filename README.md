# Resume Screening Agent

An agentic AI system that screens resumes against a job description. It retrieves evidence from a
vector database, scores every candidate requirement by requirement, and uses an LLM agent to
check that evidence and write an explainable shortlist.

**Stack:** Python · LangChain (agents and tools) · sentence-transformer embeddings · ChromaDB · Google Gemini · Streamlit · pytest

## How it works

```
Job description ──► extract requirements (bullets)
Resumes (.pdf/.txt) ──► chunk ──► embed (all-MiniLM-L6-v2) ──► ChromaDB (cosine)
                                                     │
For each candidate × requirement:
  semantic  = similarity of best-matching resume chunk (RAG)
  keywords  = distinctive requirement terms found in the resume (e.g. faiss, aws)
  → hybrid score + evidence  → requirement coverage  → ranking (0-100)
                                                     │
LangChain agent (Gemini) with 5 tools:
  list_requirements · rank_all_candidates · requirement_breakdown · search_resumes · read_resume
  → plans, calls tools, verifies claims against evidence, writes the shortlist
```

1. **Retrieval:** each resume is split into chunks, embedded and stored in ChromaDB, tagged with the candidate.
2. **Hybrid, explainable scoring:** for every JD requirement, the best-matching chunk from each resume is retrieved (semantic similarity), and distinctive requirement terms such as ChromaDB, FAISS or AWS are matched exactly (keyword evidence). Each requirement scores `0.5 × semantic + 0.5 × keyword hit`, and it counts as covered if a keyword is found or the semantic match is strong. Every point traces back to a requirement and a resume line.
3. **Agent:** the LLM decides which tools to call, verifies skills with semantic search before claiming them, and must quote evidence. It is told to ignore names, gender, age and college, and judge skills only.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env          # then put your Gemini API key in .env
```

Get a free Gemini API key at https://aistudio.google.com/app/apikey.

**Web app:**
```bash
streamlit run app.py
```

**Command line:**
```bash
python -m screener.cli --jd data/job_description.txt --resumes data/resumes
python -m screener.cli --jd data/job_description.txt --resumes data/resumes --no-agent   # scores only, no API key
```

The first run downloads the embedding model (~90 MB) once.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | (required for the agent) | Gemini API key |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Any Gemini model that supports tool calling |
| `SCREENER_THRESHOLD` | `0.55` | Semantic similarity that counts as covered without a keyword match |

## Tests

```bash
pytest --cov=screener
```

25 tests, 94% coverage. They use a deterministic keyword embedding and a scripted fake LLM, so they run
without an API key, model download or network. They cover loading, chunking, requirement extraction,
ranking, evidence retrieval, isolation between screening sessions, every agent tool, the agent's
tool-calling loop and the CLI. GitHub Actions runs them on every push.

## Sample data

`data/resumes/` contains five fictional candidates (A to E) with different profiles, from an
agentic-AI builder to a mechanical engineer, so you can see the ranking and explanations.

## Design notes and limitations

- **Similarity is not suitability.** Embedding similarity rewards wording overlap. The agent step exists to check evidence, but a human should make the final decision.
- **Fairness:** the agent is instructed to ignore personal attributes, but resumes can still carry bias (for example, gaps or wording). Treat the output as decision support, not a decision.
- **Why hybrid?** With all-MiniLM-L6-v2, pure similarity was noisy: a candidate with no vector-database experience scored 0.40 on "vector databases," close to one who used ChromaDB (0.47), because tool names get diluted inside long chunks. Adding exact keyword evidence fixed the coverage counts (A: 3/8 → 8/8, D stays 0/8), while semantic similarity still credits paraphrases.
- **The semantic threshold depends on the embedding model.** Re-tune `SCREENER_THRESHOLD` if you change models.
- **Ideas for later:** skill-level weighting (must-have vs nice-to-have), cross-encoder re-ranking, evaluation against human-labelled shortlists.
