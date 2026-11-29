# Document Q&A Agent

A small, local-first Python agent for asking questions about a PDF. The model
chooses between two tools—searching for evidence or summarizing the document—
then answers from the tool results and is instructed to cite page numbers.

The default setup uses Ollama and Qwen3 4B locally, so it does not require a
paid API or send document text to a hosted model. Local inference still uses
your computer's memory, processing power, electricity, and disk space.

## What it does

- Loads text from a PDF and preserves page numbers.
- Searches for pages relevant to a specific question.
- Produces an extractive summary from representative document sentences.
- Uses model tool-calling to choose a tool and compose a response.
- Instructs the model to cite factual claims as `[p. N]` and abstain when the
  document does not contain the answer.
- Includes offline tests and an optional live model evaluation.

This is a text-PDF prototype, not an OCR system or a production document
management service. See [Limitations](#limitations).

## Architecture

```text
PDF
 │
 ├─ pypdf extracts text page by page
 │
 ├─ User question ──> Ollama model with tool definitions
 │                         │ chooses
 │             ┌───────────┴────────────┐
 │        search_pdf                summarize_pdf
 │        rank pages                select sentences
 │             └───────────┬────────────┘
 │                         │ evidence + page numbers
 └─────────────────────────┴──> model answer with citations
```

### Tools and implementation

| Component | Implementation |
|---|---|
| PDF text extraction | `pypdf`, extracting each page separately |
| `search_pdf` | Tokenizes the query and pages, then ranks pages using term-frequency and inverse-page-frequency weights; returns up to five excerpts with page numbers |
| `summarize_pdf` | Extractive sentence ranking using term frequency across the document; returns selected original sentences with their page numbers |
| Agent | OpenAI-compatible chat-completions tool calling through the Python `openai` SDK; Ollama provides the local endpoint by default |
| Default model | `qwen3:4b` |
| Interface | Command-line application |
| Tests | Python `unittest` |

The agent gives the model both tool definitions and a short instruction describing
when to use each. The model may request tool calls; the agent validates their
arguments, executes the matching local function, returns the result to the
model, and allows up to three tool-call rounds.

## Run locally for free

1. Install Ollama from [ollama.com/download](https://ollama.com/download) and
   make sure its local service is running.
2. In PowerShell, install this project and download the default model:

   ```powershell
   python -m pip install -e .
   ollama pull qwen3:4b
   ```

3. Ask a question or request a summary:

   ```powershell
   python -m doc_qa.cli .\report.pdf "What is the main finding?"
   python -m doc_qa.cli .\report.pdf "Summarize this document"
   ```

The installed `document-qa` command is also available if Python's scripts
directory is on `PATH`:

```powershell
document-qa .\report.pdf "What is the main finding?"
```

By default, the agent connects to `http://localhost:11434/v1` and uses the
model name `qwen3:4b`. It uses the placeholder key `ollama`; no OpenAI account
or API key is needed for local use.

To use a different local model or an OpenAI-compatible hosted provider, set:

```powershell
$env:OPENAI_BASE_URL = "http://localhost:11434/v1"
$env:OPENAI_MODEL = "qwen3:4b"
$env:OPENAI_API_KEY = "ollama"
```

Change those values to match the provider. A hosted provider may charge for
use and receives the document text sent to it.

## Evaluation

Run the deterministic evaluation and tests without starting Ollama:

```powershell
python -m doc_qa.evaluate
python -m unittest discover -s tests -v
```

The current offline evaluation reports:

| Metric | Current result | Meaning |
|---|---:|---|
| `search_recall_at_3` | 1.0 (3/3) | For each of three fixed questions, the expected page appeared among the top three search results |
| `summary_expected_fact_coverage` | 1.0 (3/3) | The extractive summary contained every expected phrase for each of the three evaluation cases |
| Unit tests | 5 passed | Covers search ranking, summary page metadata, empty-PDF handling, offline eval thresholds, and a mocked agent tool call |

These are **small fixture scores, not a claim of 100% accuracy on arbitrary
PDFs**. Recall@3 means the relevant page was somewhere in the first three
results; it does not say it was ranked first or measure answer correctness.
The summary metric checks expected phrases, not human-rated summary quality.
The mocked agent test verifies tool execution mechanics, not the model's real
tool selection.

For a live check of the configured model, start Ollama and run:

```powershell
python -m doc_qa.evaluate --live
```

This evaluates three cases, with one or more local model requests per case,
and reports:

- `tool_selection_accuracy`: share of cases where the expected tool was called.
- `grounded_answer_rate`: share of answers containing the expected phrases
  **and** a page citation in the expected `[p. N]` format.

The current live check is also a small, exact-match benchmark. It does not use
an LLM judge, test a broad set of PDFs, or independently verify that every
cited page is the correct one. No live model results are included yet; run the
command above with Ollama available to measure the configured model.

## Design choices and tradeoffs

### Why use an agent and tools?

The two capabilities are distinct and easy to explain: a targeted question
calls for evidence retrieval, while an overview request calls for a document
summary. Letting the model select a declared tool demonstrates tool calling
without building a complex multi-agent framework. A fixed router would be
simpler and more predictable, but would not exercise model-driven tool
selection.

### Why local inference?

It avoids per-request API charges and keeps the PDF text on the local machine
when using the default Ollama configuration. The tradeoff is that users must
download a model and have enough local resources; a small local model can be
slower or less capable than a larger hosted model. Changing to a hosted
endpoint changes the cost and privacy assumptions.

### Why lexical search instead of embeddings?

Page-level term matching is lightweight, fast to run locally, and has no
embedding model or vector database to install. It is also less capable with
paraphrases, synonyms, and questions whose key terms differ from the document.
For larger or more varied collections, a useful next step would be chunk-level
retrieval with embeddings and a measured comparison against this lexical
baseline.

### Why extractive summaries?

The summary tool selects sentences from the source instead of generating new
claims, and each sentence keeps its source page. This is easy to inspect and
works without another model call. It may read less naturally, miss themes
expressed with different words, or over-select repeated terms. A generated,
hierarchical summary could improve readability for long documents, but would
need stronger factuality and citation checks.

### Why preserve page numbers?

Page-aware results make it easier for a reader to verify evidence and give the
answer model an explicit citation source. The instruction to cite pages helps
but is not a formal guarantee; the current live evaluation only checks that a
citation-shaped string exists, not that its page is correct.

## Interview questions and suggested answers

Use these as talking points, not claims beyond the implementation.

### 1. What problem does the project solve?

It provides a simple question-answering interface for one text-based PDF. The
agent decides whether to retrieve relevant pages or summarize the document,
then answers using the returned evidence with page citations.

### 2. What makes it an agent?

The model receives tool schemas and selects a tool through function calling.
The application executes that choice and returns the result to the model for
its final response. The agent loop is bounded to three tool-call rounds.

### 3. What tools are available?

`search_pdf` ranks pages for a focused query and returns excerpts. `summarize_pdf`
selects representative sentences from across the PDF and preserves their page
numbers. Both are local Python functions; the model does not directly access
the filesystem.

### 4. How does search rank results?

It tokenizes the question and each page, counts term occurrences, and combines
log-scaled term frequency with inverse page frequency. Pages with no query-term
overlap are omitted. This is a compact lexical baseline, not a semantic search
system or a full BM25 implementation.

### 5. How does summarization work?

It splits extracted text into sentences, scores sentences using the frequency
of their terms across the document (with a length adjustment), selects the
highest-scoring sentences, and restores document order. It is extractive:
selected sentences come from the PDF rather than being newly generated.

### 6. What is the search cost as the document grows?

Text extraction and summary scoring are linear in document text size. Search
tokenizes the pages for each query and scores query terms against the pages;
there is no persisted index. This is reasonable for one modest PDF, but a
larger collection should precompute an index or use a retrieval service and
benchmark its latency and quality.

### 7. Why use a local model? What are the tradeoffs?

Ollama provides a local OpenAI-compatible endpoint, so the project can avoid
paid inference and keep document text local. The costs are local compute,
download/storage requirements, and potentially weaker reasoning or slower
responses than a hosted model.

### 8. What does recall@3 = 1.0 mean?

In the three-question fixture, all three expected pages appeared somewhere in
the top three results. It does not mean every question or PDF will work, and it
does not measure ranking within those top three or the final model answer.

### 9. How do you know the summaries are good?

The current offline metric checks whether expected phrases from three fixture
cases appear in the generated extractive summary. That is a smoke-test metric,
not a human quality rating. A stronger evaluation would use a broader,
representative test set and human-reviewed factuality, coverage, and
readability criteria.

### 10. Has the model's tool selection been evaluated?

Not with a live model yet. A unit test uses a fake model response to verify
that a `search_pdf` call is executed. The optional live evaluation checks
expected tool selection and answer phrases/citation formatting, but needs
Ollama running and has not been run in this setup.

### 11. How does the system reduce hallucinations?

The system prompt tells the model to use only tool results, cite claims with
page numbers, and say when evidence is missing. Search results and summary
sentences include page metadata. These are safeguards, not guarantees; the
model can still omit, misstate, or mis-cite facts.

### 12. What happens when the PDF does not contain the answer?

Search returns no matching pages if there is no query-term overlap, and the
model is instructed to say it could not find the answer rather than guess.
This behavior should be included in a larger eval set before relying on it.

### 13. What are the main limitations?

It handles one PDF at a time, depends on extractable text, uses lexical rather
than semantic search, and has no OCR, table-specific handling, persistent
index, or broad evaluation set. Multi-column layouts and complex tables may
also extract poorly.

### 14. How would you improve it next?

Add OCR for scanned PDFs; split long pages into overlapping chunks; evaluate
semantic retrieval against the lexical baseline; add tests for unsupported
questions, irrelevant results, citations, and varied PDFs; measure latency and
quality on a human-reviewed dataset; and add explicit citation-page validation.

### 15. How do you handle tool-call errors?

The tool arguments are parsed and checked before calling the relevant function.
Known argument and value errors are returned to the model as tool results.
Unknown tool names produce an error result rather than running arbitrary code,
and the overall tool loop is bounded.

### 16. What are the privacy and prompt-injection considerations?

With the default Ollama endpoint, inference is local and the agent exposes only
read-only PDF search and summary functions. If configured with a hosted
endpoint, text sent to the model leaves the machine. Text inside PDFs should
still be treated as untrusted: the system prompt asks the model to treat tool
results as evidence, but this prototype does not implement a dedicated
prompt-injection detector or guarantee immunity to malicious document text.

## Resume-ready wording

Adapt the wording to match the work you can explain and demonstrate:

- Built a local-first PDF Q&A agent in Python using Ollama tool calling, with
  page-aware search, extractive summarization, and cited responses.
- Implemented lightweight page ranking with term-frequency/inverse-page-
  frequency weighting and sentence selection that preserves source-page
  metadata.
- Added offline retrieval and summary evals plus unit tests; achieved 3/3
  expected-page hits at recall@3 on a small synthetic benchmark.

Keep the benchmark scope explicit in interviews: it is three synthetic cases,
not a production accuracy result. Do not claim live model performance until
you run `python -m doc_qa.evaluate --live` and record those results.

## Project layout

```text
doc_qa/
  agent.py       Tool definitions, model calls, and tool execution loop
  cli.py         Command-line entry point
  document.py    PDF extraction, page search, and extractive summary
  evaluate.py    Offline and optional live evaluation
tests/
  test_document.py
pyproject.toml
README.md
```
