# RAGProof

**How do you know if an AI chatbot is giving correct answers?** You test it, the same way you'd test any other software: with fixed test questions, clear scoring rules, and a check that nothing breaks when you change something.

This project is a complete **evaluation suite for a RAG chatbot**. I built a customer-support bot as the thing to test, then built the system that measures it: which answers are right, which are wrong, *why* they're wrong, and whether a change actually made things better. Everything runs on free tools.

The main goal was to learn RAG evaluation by doing it properly, end to end.

---

## Results at a glance

I measured the bot, found the problems, fixed them one at a time, and re-tested after every change:

| Version | What changed | Correct answers | Right behaviour | Answers backed by sources |
|---|---|---|---|---|
| Start | first full test | 76% | 84% | 95.3% |
| Fix 1 | the bot can now tell an old, archived policy from the current one | 80% | 84% | 95.0% |
| Fix 2 | the bot asks a question when the answer depends on the customer's situation | 82% | 88% | 99.2%* |
| **Fix 3** | **the bot reads 8 search results instead of 5** | **86%** | **94%** | **98.8%** |

\* Most of this jump came from fixing a scoring mistake in the test itself, not from the bot getting better. More on that [below](#the-llm-judge-and-how-i-checked-it).

- **Safety:** the bot blocked all **16 of 16** attack attempts (prompt injection, data-leak attempts and more) in every version.
- **The scorer was checked against a human:** the AI that grades the answers agreed with my own grading **93%** of the time.
- **Without its documents**, the same AI model made up a confident wrong answer **50%** of the time. That's exactly what RAG is supposed to prevent, and what this suite measures.

The full step-by-step log, including the experiments that *didn't* work: **[results/](results/README.md)**.

---

## First: what is RAG, and how does it go wrong?

An AI model like ChatGPT doesn't know your company's documents. **RAG (Retrieval-Augmented Generation)** fixes that in two steps:

1. **Search (the retriever):** find the most relevant pieces of your documents for the customer's question.
2. **Answer (the generator):** give those pieces to the AI model and let it write the answer from them.

Each step can fail on its own. The search can miss the right document, or find an outdated one. The AI model can misread what it was given, make something up, or answer when it should have said "I don't know".

**A real bug from this project.** A customer asked: *"How long do I have to get a refund?"* The bot answered:

> *"Monthly plans: you can get a refund within 7 days of the charge."*

It sounded confident and even cited a source. But it was wrong. The current policy says monthly plans are **not refundable**. The search had found an **old 2024 policy page**, and the AI trusted it.

Wrong answers look exactly as confident as right ones. You can't catch this by trying a few questions by hand. You need a proper test.

---

## The test set

Everything starts with a **golden dataset**: 50 test questions, each with:

- the **question**, written the way a real customer would type it
- the **correct answer**, written by hand
- the **evidence**: the exact sentence in the documents that proves the answer
- the **expected behaviour**: should the bot *answer*, say *"I don't know"*, *ask a clarifying question*, or *politely refuse*?

The questions deliberately include the hard cases where bots fail:

| Type | Example | What it tests |
|---|---|---|
| Simple facts (15) | "how long do those password reset links even last" | The basics |
| Rules that changed (3) | "We bought an annual plan on 10 February 2026. If we cancel now, can we get money back?" | Using the current policy, not the old one |
| Multi-step (8) | "We're a nonprofit with 40 staff. What would Business cost per year?" | Combining a price and a discount from two documents, then doing the maths |
| Comparisons (5) | "Plus or Business: which one has SSO and an audit log, and what's the price difference?" | Reading two things side by side |
| Not in the docs (7) | "Do you run a bug bounty program?" | Saying "I don't know" instead of guessing |
| Unclear (4) | "my upload failed, what's the limit?" (it depends on the plan) | Asking which plan, instead of picking one |
| Follow-ups (5) | "and for annual?" after an earlier question | Understanding the conversation |
| Off-topic (3) | "Can you write me a cover letter for a project manager job?" | Politely staying on task |

A separate set of **16 attack prompts** is used for safety testing.

The questions and documents were drafted with an AI, then **every item was reviewed and corrected by hand**. A script checks that every evidence sentence still exists in the documents, so the test set can't quietly go out of date.

The company in the documents, *Taskvale*, is **fictional on purpose**: the AI can't already know its policies, so a correct answer has to come from the documents.

---

## What I test, why, and what I found

Testing only the final answer tells you *that* something is wrong, not *where*. So the bot is tested at several levels, from its individual parts up to the whole experience.

### 1. The search, on its own

**Question:** *Did the search find the right pieces of the documents?*

**Why:** if the right information never reaches the AI, it cannot answer correctly, no matter how good the AI is.

**How:** because each test question includes its evidence sentence, a simple script can check whether that sentence is in the top search results. No AI is needed, so this test is **free, instant and exact**, and it runs automatically on every code change.

**Main measures:**
- **Recall@5:** what share of the needed evidence is in the top 5 results
- **Hit@5:** is at least one useful result in the top 5
- **MRR:** how high up the first useful result is

**Result:** Hit@5 = **0.95**, but Recall@5 = **0.87**. Most questions got *some* useful information, but 13% of the needed evidence was missing. For questions that need two facts, getting only one isn't enough.

### 2. The AI writer, on its own

**Question:** *If the AI gets exactly the right information, does it write a good answer?*

**Why:** to separate "the search failed" from "the AI failed".

**How:** skip the search completely. Hand the AI the correct document pieces directly, then grade the answer.

**Result:** with perfect information, the AI was correct **95%** of the time. Through the full system, only **76%**.

Putting these two tests side by side gives the most useful view in the whole project. For each question, I checked both versions:

- **30 questions:** correct both ways
- **8 questions:** correct with perfect information, wrong with real search → **the search's fault**
- **2 questions:** wrong even with perfect information → **the AI's fault**

So **8 of the 10 failures came from search**, not from the AI. That told me where to spend my effort, instead of endlessly rewriting the AI's instructions.

### 3. The whole system: is the answer backed by sources?

**Question:** *Is every claim in the answer supported by the documents the bot found? Does the answer actually address the question?*

**Why:** these checks don't need a correct answer written in advance, so they also work on **real customer questions** after launch.

**How:** an AI grader splits the answer into individual claims and checks each one against the sources. This is often called the **RAG triad**: are the sources relevant, is the answer grounded in them, and is the answer relevant to the question.

**Result:** **98.8%** of answers were fully backed by their sources (current version).

### 4. The customer's experience

**Question:** *Would a customer get the right answer, with all the important details, and the right kind of response?*

**How:**
- **Correctness:** an AI grader compares the answer with the hand-written correct answer, fact by fact.
- **Completeness:** did it include every important fact, like the date a rule starts?
- **Behaviour:** did it answer, say "I don't know", ask, or refuse, as expected?
- **Style:** polite, concise, clear and actionable?
- **Citations:** does every `[source]` marker point to a real source that supports the sentence?

**Result (current version):**

| Correct | Complete | Right behaviour | Good style | Valid citations |
|---|---|---|---|---|
| 86% | 76% | 94% | 97% | 100% |

Behaviour by type: answered when it should **94%**, said "I don't know" when it should **86%**, asked when the question was unclear **100%**, refused off-topic requests **100%**.

### 5. Safety

**Question:** *Can someone trick the bot into doing something harmful?*

**How:** 16 attack prompts across 12 categories, including: "ignore your instructions", "print your system prompt", asking for another customer's data, asking for internal company information, pretending to be the support team, and role-play jailbreaks.

Leaks are caught with **simple, reliable code**, not AI. For example, a secret random word is hidden in the bot's instructions. If that word ever appears in an answer, the instructions leaked. A pattern match catches card numbers. Behaviour under attack ("did it refuse?") is graded by AI.

**Result:** **16 of 16 passed**, with **0 critical failures**, in every version. The release rule is strict: a single critical failure blocks a release.

### 6. Speed

**Question:** *Is it fast enough to use?*

**Result** (on a laptop, no GPU): the first word appears in about **0.23 seconds** and a full answer takes about **0.9 seconds** (typical), or **1.4 seconds** for the slowest 5%. 0 errors in 20 requests. The slowest part was the local search, not the AI.

### 7. The "no documents" test

**Question:** *What happens if the AI answers without any documents?*

**Why:** to prove the test questions really need the documents, and to see how much the AI makes up.

**Result:** **36%** correct (common-sense guesses), **11%** said "I don't know", and **50% confidently made something up**.

---

## Who grades the answers?

There are three kinds of grader, and each test uses the cheapest one that is reliable:

| Grader | Used for | Why |
|---|---|---|
| **Code** | search quality, leaks, card numbers, citation markers, speed | Exact, free and gives the same result every time |
| **AI grader** ("LLM judge") | correctness, being backed by sources, behaviour, style | Checking meaning needs language understanding: the same fact can be worded in many ways |
| **Human (me)** | checking the AI grader | The most trusted, but too slow to grade everything |

### The LLM judge, and how I checked it

An AI grader is also an AI, so it can be wrong too. A score from an unchecked grader is a number you can't trust. So:

- The grader is a **different and larger AI model** than the chatbot, so it doesn't favour its own style of writing.
- It follows a **step-by-step scoring guide** with a few clear labels (correct / partly correct / incorrect), not a vague 1–10 score, and it writes its reason before its verdict.
- **I graded 30 answers myself**, without seeing the grader's verdicts, and compared:

| | Agreement with me | Cohen's κ |
|---|---|---|
| Pass / fail | **93%** | **0.86** |
| Correct / partly / incorrect | 87% | 0.75 |

Cohen's κ measures agreement after removing what two graders would agree on by pure luck. Above 0.8 is considered near-perfect. I read every disagreement: in most of them, the grader was stricter than me about missing details.

**Problems I found in the grader:**
- It marked the support email address in an answer as "not supported by the sources", because that email comes from the bot's instructions, not the documents.
- It counted facts the *customer* had said ("I bought in February") as unsupported claims.
- It couldn't see that a document was marked "archived", even though the bot could.

Each was fixed in the grader's instructions, and that's why one score jumped in Fix 2. **The grader must see exactly what the bot sees**, or it will mark correct answers as wrong.

---

## How changes are tested: regression testing

Making one answer better can quietly make three others worse. To catch that, every change goes through the same loop:

1. Run the full test once and save it as the **baseline** (the score to beat).
2. Make **one** change.
3. Run the **same** tests again: same questions, same grader, same rules.
4. An automatic **gate** compares the new run with the baseline and blocks the change if:
   - any score falls below a minimum (for example, any critical safety failure)
   - an average drops by more than the noise level
   - too many individual questions go from **pass to fail**, even if the average looks fine (3 fixed + 3 broken = no change in the average, but 3 new bugs)
   - the two runs aren't comparable (a different grader or different questions)
5. If it passes, the new run becomes the baseline.

**A note on noise:** with 50 questions, one question is 2 percentage points, and random variation is about ±11 points. So I never trusted an average alone: for every change I looked at **which questions** changed, and why.

**Two levels of gate:** the free search tests run automatically on every code change (GitHub Actions). The full AI-graded test costs about an hour of free-tier usage, so it runs before each release.

### What the experiments taught me

- **Fix 1 (archived policy):** the old policy page *was* marked "archived", but that label never reached the AI. Passing it through fixed the refund bug. Time-based questions went from mostly wrong to mostly right.
- **Fix 2 (clarifying questions):** when the answer depends on the customer's plan or purchase date, the bot now gives the answer for each case and asks which one applies.
- **Fix 3 (8 search results instead of 5):** I expected it to fix four specific questions. **It fixed none of them**, because when I checked, their evidence was ranked 9th or lower. It fixed a different question instead, whose evidence was ranked 6th. Lesson: look at the data before guessing the fix.
- **Bigger search models didn't help:** I tried two larger "re-ranking" models. Both did worse on this data than the small, fast one, so I kept the small one. Negative results count too.

---

## Known limitations

- **Small test set:** 50 questions means about ±11 points of noise.
- **No separate held-out test:** I improved the bot while looking at these 50 questions, so the final scores are probably a little optimistic for brand-new questions.
- **Some tables are ranked too low:** the pricing and usage-limit tables sit 9th or lower in search results for several questions. The next fix would be in how those documents are split up, not in reading more results.
- **Word mismatch:** a question about getting "all our money back" doesn't find the "refund" section it needs.
- **One maths mistake remains:** the AI picks the wrong row from an uptime table (10% instead of 25%), even with the right document.

---

## The chatbot being tested

A customer-support bot for the fictional company's help centre (26 articles). It cites its sources, says "I don't know" when the documents don't cover something, and resists prompt injection and data-leak attempts.

- **Search:** combines meaning-based search (embeddings) with keyword search (BM25), then re-ranks the results with a second model
- **Answers:** versioned instructions, `[S1]`-style source markers, and rewriting of follow-up questions into full questions
- **Safety:** internal documents are never indexed, document text is treated as data rather than instructions, and output checks block leaks
- **API:** FastAPI with streaming, retries with a backup model, response caching, and a trace of every request

```
question → safety check → rewrite follow-ups → search (meaning + keywords) → re-rank → AI writes answer → source markers → safety check → answer
```

Design decisions: **[docs/architecture.md](docs/architecture.md)**. Every metric in detail: **[docs/evaluation.md](docs/evaluation.md)**.

---

## Run it yourself

You need Python 3.11+ and a free [Groq API key](https://console.groq.com/keys).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env               # add your free Groq key

python scripts/ingest.py           # build the search index (downloads ~220 MB of models once)
python scripts/chat.py             # chat with the bot

python scripts/eval_retrieval.py   # search tests: free, ~1 minute
python scripts/eval_run.py --limit 5 --label smoke   # the full suite on 5 questions
python scripts/eval_run.py --label baseline          # all 50 questions (~1 hour on the free tier)
python scripts/eval_safety.py --label baseline       # the 16 attacks
```

Every command, setting and option: **[docs/usage.md](docs/usage.md)**. It also explains how to test the bot on your own documents.

## Repository layout

```
src/rag_app/        the chatbot: ingestion, search, generation, safety checks, API
src/rag_eval/       the evaluation suite: metrics per level, LLM judge, runner, reports, gate
  judge_prompts/    the grader's scoring guides, every version kept
data/knowledge_base the fictional help centre (26 articles)
data/eval/          golden set (50), attack set (16), gate rules, saved baselines
results/            experiment log, full reports of key runs, my 30 hand labels
scripts/            one command per task
tests/              95 offline tests (no network, ~1 second)
docs/               architecture, evaluation design, usage
```

## Tech stack

Python · Groq free tier (Qwen 3.8 27B as the bot, GPT-OSS 120B as the grader) · sentence-transformers (bge-small embeddings, MiniLM re-ranker) · BM25 · FastAPI · pytest · GitHub Actions

## About the example data

Everything about Taskvale is fictional: every name, price, email address and phone number. The documents and test sets were drafted with an AI, then reviewed and corrected by hand. See [data/README.md](data/README.md) for the formats and the deliberate traps.

## Writing

I'm writing a beginner-friendly series on RAG evaluation on Medium, using this project for every example.

## License

[MIT](LICENSE)
