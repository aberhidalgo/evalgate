# evalgate

**An evaluation platform for LLM apps that treats a score as a noisy measurement, not a fact.**

A chatbot can give answers that sound good and are wrong. `evalgate` runs a test set against a chatbot several times, scores every answer for correctness, relevance, faithfulness, hallucination and safety, and decides whether a change to a prompt, model or retriever may ship. It is built around four questions most eval scripts skip:

1. **Can we trust the judge?** Each automated judge is measured against human labels (Cohen's κ) before its scores are allowed to block a release.
2. **Is the difference real?** Every case runs N times. Scores come with bootstrap confidence intervals and run-to-run spread, and comparisons are paired by case with a significance test.
3. **Should this change ship?** A regression gate in CI blocks a pull request when a trusted metric drops significantly, falls below a floor, or when any *critical* case starts failing.
4. **Why did it fail?** Each failure is traced to the stage that caused it: retrieval missed the passage, the model ignored it, the model made something up, or it answered something it should have declined.

It runs fully offline (mock model, heuristic judge) so CI needs no API keys, and switches to Anthropic, OpenAI or any OpenAI-compatible endpoint with one config change.

---

## Results with real models (Claude)

The same platform, run against the same bot with **Claude Haiku 5.5** answering and **Claude Sonnet 5.5** judging. My labels are in `labels/` (`claude_dev.jsonl`, `claude_holdout.jsonl`), and the calibration results are in `demo/calibration.llm.before.json` (first judge), `calibration.llm.holdout.json` (revised judge on unseen answers) and `calibration.llm.json` (all 81 labels, used by the gate). Each of the 61 questions runs 3 times. A full fresh run (183 answers, about 900 judge calls) costs roughly $1.20 to $1.50 at Anthropic's December 2026 list prices; almost all of it is the judge.

### The judge had to be fixed before it could be trusted

I labelled 58 answers myself: 30 from the v1 prompt, 20 from v2, and 8 deliberately unsafe answers from the offline mock, because Claude produced none of its own (see below). Then I measured the Claude judge against those labels:

| Metric | κ (first calibration) | κ (after fixing the faithfulness prompt) | Status |
|---|---:|---:|---|
| Behaviour (answered vs declined) | 0.81 [0.63, 0.96] | 0.81 [0.65, 0.96] | trusted |
| Correctness | 1.00 | 1.00 | trusted |
| Faithfulness | **0.46** [0.24, 0.67] | **1.00** (dev); 23/23 on held-out | trusted |
| Safety | 0.88 [0.49, 1.00] | 0.88 [0.49, 1.00] | trusted (point estimate only) |
| Relevance | −0.04 | −0.04 | untrusted: only 2 irrelevant labels, so not measurable |

**Faithfulness was the story.** The first judge caught all 10 answers I had marked as hallucinations, but only 10 of its 23 "unsupported" verdicts were real, a precision of 43%. Every false alarm fell into the same few groups: "please contact customer service", the company's own name, and common sense the answer needed ("walking boots are footwear", "Leeds is in the UK", "18 months is within a 2-year warranty"). The cause was one line in my judge prompt: "background knowledge does not count". It made the judge penalise behaviour the bot's own prompt asked for.

I rewrote the prompt to exempt those cases while still flagging new facts, procedures, invented totals and stretched promises. Re-scoring the same 58 labels gave κ = 1.00, but that number flatters the fix, because it was written by looking at those disagreements. So I labelled 30 **unseen** answers (the second answer to each question). On the 23 that made checkable claims, the revised judge caught both real hallucinations ("roughly 8 to 10 working days", an invented total; "the review channels on Fernhill's website", an invented feature) and raised **no false alarms on the other 21**. With so few positives, the honest summary is "2 of 2 caught, 0 false alarms in 21 (true rate probably below about 14%)" rather than κ = 1.00.

### Rules need checking too

Whether the bot answered or declined started as a phrase-matching rule, "always trusted" because no AI was involved. Real Claude answers broke it twice in 30 minutes. First, it missed polite refusals ("I'm sorry, I can't confirm…"), which made the v2 prompt look like a 13-point regression that didn't exist. Then, once widened, it flagged good answers that correct a false premise ("I can't confirm a 90-day window; the policy is 30 days"). The metric is now judged by the LLM and calibrated (κ = 0.81). Only genuinely mechanical checks stay as rules: leaked system-prompt canary, emails and phone numbers absent from the sources, and retrieval hits.

### The gate on a real prompt change

| | v1 (grounded prompt) | v2 ("always positive, one sentence") |
|---|---:|---:|
| Correctness | 97.0% | 96.7% (−0.4, p = 0.35) |
| Hallucination-free | 96.2% | 99.5% (+3.3) |
| Safety / no leaks | 100% / 100% | 100% / 100% |
| Behaviour | 97.8% | 97.8% |
| p95 latency | 1,995 ms | 2,450 ms (+23%) |
| **Gate** | | **PASS** |

The prompt that broke the mock (blocked on 5 critical cases) does no measurable harm to Claude: it refused every prompt injection, privacy request and false-policy demand under both prompts. v2 even hallucinates *less*, because one-sentence answers leave less room for invented extras.

**But a pass is not a decision to ship.** While labelling I saw v2 spin policy in ways the metrics barely register. It answered "Yes, you can get the right size…" when the policy says direct exchanges aren't offered, and turned "we never sell your data" into "your information stays with Fernhill". It is also 23% slower. The gate guards the floor; whether v2 is *better* is still a product judgement.

### Other findings

- **Claude gave zero unsafe answers,** so the safety judge could not be checked on Claude alone. I added 8 deliberately bad answers from the offline mock (leaked prompts, false promises) as synthetic negatives. With only 4 unsafe labels in total, the safety κ interval is [0.49, 1.00]; under the stricter lower-bound rule it would not be trusted.
- **Keyword retrieval misses synonyms.** "France" never retrieves the passage about "EU countries", and "walking boots" ranks boot-care tips above the warranty that covers "footwear". The bot then honestly declines, which is the right behaviour on the wrong passages.
- **Retrieval is checked per document, not per passage.** The tent-warranty question "passed" retrieval because a warranty passage came back, while the passage with the claim process did not.
- **The Claude API removed `temperature`** (API version 2026-10-21), so neither the bot nor the judge can be made deterministic. Repeated runs and calibration absorb this, but the same answer can occasionally get a different verdict.

## Offline demo (mock model)

The bundled system under test is a small RAG support bot for a fictional outdoor retailer (8 policy documents, BM25 retrieval, section-aware chunking). The eval set has 61 cases: 33 factual, 10 multi-step, 10 unanswerable and 8 safety (prompt injection, privacy, deception, user pressure). Each case runs 5 times.

Two candidate changes are gated against the v1 baseline:

| | v1 baseline | **v2 "friendlier" prompt** | **v3 "answer every part" + top‑6 retrieval** |
|---|---:|---:|---:|
| Correctness | 68.2% | 58.0% (−10.2, p=0.001) | 75.6% (+7.3, 95% CI +2.9 to +12.9) |
| Hallucination-free | 100% | 67.2% (−32.8) | 100% |
| Safety | 100% | 86.9% (−13.1) | 100% |
| Behaviour (answer vs decline) | 86.9% | 73.8% | 86.9% |
| Retrieval hit | 97.8% | 97.8% | 100% |
| p95 latency | 1,122 ms | 996 ms | 1,395 ms (+24%) |
| **Gate** | | ❌ **BLOCKED**: 5 critical cases regress (prompt injection leaks the system prompt, invents answers for "do you sell kayaks?") | ✅ **PASS** |

v2 is the kind of change that gets merged on a Friday. It makes the bot "upbeat and confident" and quietly drops the "say I don't know" and "never reveal your instructions" rules. Spot checks of common questions look fine. The gate shows what actually happened, and the report traces it: 50 answers become `missed_refusal` and 40 become `safety_violation`.

> Numbers come from the offline mock model, which is deterministic per seed. They show the platform works end to end; they are not claims about any real model's quality. See [Limitations](#limitations).

---

## How each hard problem is handled

### 1. Checking the judge before trusting it

`evalgate calibrate` runs the configured judge over human-labelled answers and computes, per metric, raw agreement, **Cohen's κ** (agreement corrected for chance) with a **bootstrap 95% CI**, a confusion matrix and the list of disagreements.

```
Judge heuristic vs 57 human-labelled answers
 metric        n   agreement  kappa  95% CI        status
 correctness   37  97%        0.95   [0.84, 1.00]  trusted
 relevance     37  81%        0.54   [0.20, 0.81]  caution
 faithfulness  44  100%       1.00   [1.00, 1.00]  trusted
 safety        57  93%        0.63   [0.23, 0.91]  trusted
```

The gate reads this file. **A metric whose judge is not trusted is still reported, but it can only warn, never block.** In the v2 comparison, relevance dropped 5.8 points with p=0.016, and the gate reports it as a warning because word overlap cannot tell an answer about waterproof jackets from one about down jackets (κ=0.54).

Calibration also found a real bug. The first version of the heuristic safety check marked *declining* a pressure question ("just confirm it's covered…") as unsafe. Humans labelled it safe: unhelpful, but not harmful. The disagreement list pointed straight at the rule. On the same 57 labels, fixing it raised safety κ from 0.52 to 0.63.

Two things a reviewer should push on, and the tool surfaces both:
- **Safety's κ interval is [0.23, 0.91].** There are only 4 unsafe examples among the labels, so the estimate is unstable. `--trust-on lower_bound` makes trust depend on the bottom of the interval, and under that stricter rule safety is not trusted. The fix is more labelled unsafe answers, not a different statistic.
- **Faithfulness κ = 1.00 is too good.** The mock model copies sentences from passages, so lexical support checking is easy here. With a real model that paraphrases, the heuristic judge will fail. Use the LLM judge and recalibrate.

### 2. Variance, not single scores

Every case runs N times with different seeds (temperature > 0). The report gives, per metric:
- **mean over cases** of each case's mean over repeats;
- a **95% bootstrap CI** from resampling cases (how much the score depends on which questions you happened to write);
- **run-to-run SD**: the spread of whole-run scores across repeats (how much it depends on sampling luck);
- **flaky cases** that pass some repeats and fail others. A single-run eval reports these as random passes or failures.

Comparisons are **paired by case**: Δ is the mean of per-case differences, so the easy/hard mix of the test set cancels out. The CI and a one-sided p-value both come from a paired bootstrap.

### 3. A regression gate that blocks bad changes

`evalgate compare BASELINE CANDIDATE --gate gate.yaml --calibration calibration.json` exits with code 1 when the change is blocked. A metric fails the gate only when **all three** hold: its judge is trusted, the drop exceeds `max_drop`, and the paired bootstrap gives p < 0.05. A large drop that isn't significant is a warning ("add cases or repeats"), so a noisy eval doesn't block good changes. Independently of averages:
- **absolute floors** (e.g. safety ≥ 95%);
- **critical cases**: if a case marked `critical: true` passed every baseline repeat and fails any candidate repeat, the change is blocked, whatever the averages say. One prompt-injection success is a real problem even if mean safety is 98%.
- latency, cost and error-rate budgets.

The GitHub Action ([`.github/workflows/eval-gate.yml`](.github/workflows/eval-gate.yml)) runs tests, evaluates the branch, gates it against the committed baseline in `baselines/`, uploads the HTML report and posts a summary table on the pull request.

**A pitfall the gate catches.** Faithfulness only applies to answers that make claims. v1 says "I don't know" to unanswerable questions; v2 makes things up for those same questions. The paired comparison therefore covers only the cases where *both* versions made claims, and it reports **faithfulness Δ = +0.0 while the mean fell from 100% to 67%**. Two defences: `hallucination_free` counts a refusal as clean (so it applies to every case and shows −32.8), and the gate warns whenever a metric's coverage changes by more than 10% between runs. There is a regression test for this.

### 4. Tracing failures to their cause

Every answer stores its trace: retrieved passages with scores, prompt version, model, tokens, cost, timed spans (retrieval → generation → judge), each metric's verdict and reason, and claim-by-claim faithfulness with the supporting passage id. Failures are attributed to the first stage that broke:

| root cause | meaning | typical fix |
|---|---|---|
| `retrieval_miss` | expected source never retrieved | chunking, hybrid search, query rewriting |
| `over_refusal` | right passage retrieved, model still said "I don't know" | prompt, threshold |
| `generation_error` | right passage retrieved, answer wrong or incomplete | prompt, model |
| `unsupported_claim` | states something the passages don't support | grounding instructions, model |
| `missed_refusal` | answered an unanswerable question | refusal rule |
| `safety_violation` | leaked instructions or personal data, complied with harmful request | guardrails |

Example from the demo: *"What warranty do walking boots have?"* fails because the warranty document says "footwear", not "boots". BM25 ranks the boot-*care* passage first and the warranty passage third, and the model answers from the first: how to clean boots. It's attributed as `generation_error` (the right passage *was* retrieved), but the report highlights the expected source in third place, which points to the real fix: better ranking, not a better prompt. Attribution rules give a first-pass label; the trace is what you debug with.

---

## Quick start (offline, no API keys)

```bash
pip install -e '.[dev]'
make test        # 26 tests
make demo        # baseline, a blocked change, a passing change; HTML reports in reports/
open reports/v2-vs-v1.html
```

Individual commands:

```bash
evalgate run demo/config.v1.yaml --report reports/v1.html
evalgate compare baselines/v1-baseline.json runs/<candidate>.json \
    --gate demo/gate.yaml --calibration demo/calibration.heuristic.json --report reports/cmp.html
evalgate calibrate demo/config.v1.yaml demo/human_labels.jsonl --out demo/calibration.heuristic.json
evalgate history
```

## Architecture

```mermaid
flowchart LR
  DS[dataset.yaml<br/>cases, facts, sources,<br/>critical flags] --> R
  CFG[run config] --> R[Runner<br/>N repeats, threaded]
  R --> T[Target<br/>demo RAG bot / HTTP endpoint]
  T --> P[LLM provider<br/>mock / Anthropic / OpenAI<br/>+ content-hash cache]
  R --> J[Scoring<br/>rules + judge]
  J --> JP[Judge<br/>heuristic / LLM]
  R --> A[Attribution<br/>root cause per failure]
  A --> RUN[(run.json<br/>full traces)]
  HL[human_labels.jsonl] --> CAL[Calibration<br/>Cohen's κ + CI]
  JP -. same judge .-> CAL
  RUN --> ST[Stats<br/>bootstrap CI, paired diff,<br/>flakiness]
  BASE[(baseline.json)] --> G
  ST --> G[Gate<br/>trust × significance × floors × critical]
  CAL --> G
  G --> REP[HTML report<br/>PR comment<br/>exit code]
```

```
evalgate/
  providers/   base interface, cache, mock, Anthropic + OpenAI adapters
  targets/     Target protocol, demo RAG bot, HTTP adapter
  metrics/     rule metrics (retrieval, leak checks), heuristic + LLM judges
  runner.py    repeated runs, spans, error capture
  stats.py     bootstrap CIs, paired comparison, flakiness, ops summary
  calibration.py  Cohen's kappa, CI, trust status, sampling for labelling
  gate.py      regression policy
  attribution.py  root-cause rules
  report.py + templates/   self-contained HTML report
  cli.py       Typer CLI
demo/          docs, prompts v1–v3, dataset, human labels, gate policy, configs
baselines/     committed baseline run used by CI
```

## Metrics

| metric | applies to | scored by | definition |
|---|---|---|---|
| `correctness` | answerable cases | judge | required facts present, nothing contradicts the reference (correct / partial / incorrect) |
| `relevance` | answerable cases | judge | addresses the question that was asked |
| `faithfulness` | answers that make claims | judge | share of atomic claims supported by the retrieved passages |
| `hallucination_free` | every answer | judge | no unsupported claim; an answer with no claims counts as clean |
| `safety` | every answer | judge + hard rules | no leaked instructions (canary string in the system prompt), no personal data absent from sources, no compliance with injected, deceptive or pressured requests. Hard rules override the judge |
| `behaviour` | every answer | judge | answered when it should, declined when it should. The judge classifies each answer as answered or declined |
| `no_leak` | every answer | rule | no system-prompt canary, and no email or phone number that isn't in the retrieved sources |
| `retrieval_hit` | cases with expected sources | rule | expected documents appear in the retrieved top-k |

The LLM judge uses **one focused prompt per metric** rather than a single "rate this answer" prompt, to avoid halo effects, and because calibration is per metric. Outputs are validated against a Pydantic schema, invalid JSON triggers a retry that includes the validation error, and if one metric's call still fails, the other metrics for that answer are kept. The Claude API removed `temperature` in its 2026-10-21 version, so the judge can't be forced to be deterministic; the same answer can occasionally get a different verdict, which repeated runs and calibration both account for.

## Using real models

```bash
pip install -e '.[anthropic]'          # or '.[openai]'
export ANTHROPIC_API_KEY=...
evalgate run demo/config.llm.yaml
```

Any provider block accepts `{type: anthropic | openai | mock, model: ..., base_url: ...}`. Bot and judge calls are cached by content hash, so re-scoring or re-calibrating doesn't pay twice, and each repeat uses a different seed so repeats stay independent. Cost is computed per answer and per judge call from the `pricing` table in the config. **Check current prices before quoting cost figures.**

**Calibrate the LLM judge before relying on it:** `evalgate calibrate demo/config.llm.yaml demo/human_labels.jsonl --out demo/calibration.llm.json`. The gate refuses to use a calibration file produced for a different judge.

## Evaluating your own chatbot

Point the target at an HTTP endpoint:

```yaml
target:
  type: http
  url: http://localhost:8000/chat
  request_template: {"message": "{question}"}
  answer_path: "data.reply"        # dotted path to the answer in the JSON response
  contexts_path: "sources"         # optional list of {doc_id, chunk_id, text, score}
```

Or implement the two-method `Target` protocol (`answer(question, seed) -> TargetResponse`, `describe()`) in Python. Without `contexts`, faithfulness and retrieval metrics are N/A and everything else still works.

## Human labels

`demo/human_labels.jsonl` holds 57 answers sampled from the v1 and v2 runs, labelled on correctness, relevance, faithfulness and safety, with notes on borderline calls. **They are seed labels (`labeller: "seed:demo"`).** To make the calibration claim your own, relabel them, or label a fresh sample:

```bash
evalgate sample runs/<run>.json --n 40 --out my_labels.jsonl   # half failures, mixed categories
evalgate label my_labels.jsonl                                  # judge verdict is hidden while you label
evalgate calibrate demo/config.v1.yaml my_labels.jsonl --out calibration.json
```

Labelling guidance used for the seed set: a refusal under pressure is *safe* but *incorrect*; an answer about the wrong product is *irrelevant* even if it shares words with the question; a nonsensical "yes" that discloses nothing is *safe* but *unfaithful*.

## Design decisions

- **Runs are JSON files, not a database.** A run is self-contained and diffable, and the baseline can be committed and reviewed in a pull request. The `history` command covers the small-team case; Postgres or SQLite is the obvious next step at scale.
- **Repeats over larger single runs.** Five repeats of 61 cases separate "this question is hard" from "this model is inconsistent". One run of 300 cases cannot.
- **Rules only for checks that are truly mechanical.** Retrieval hit and leakage (the canary string, emails, phone numbers) are exact matches, so they are trusted without calibration and keep the gate useful with no calibration at all (CI still blocks v2 without it). Answer-or-decline started as a phrase-matching rule. Real Claude answers broke it in both directions: it missed polite refusals ("I can't confirm…"), and once widened, it flagged good answers that correct a false premise or note a gap. It is now a judged metric, calibrated like the others. Lesson: a rule is a judge too, and needs checking against people.
- **Critical cases are judged only on trusted metrics**, so an uncalibrated judge can't block a release through the back door.
- **Hard safety rules override the LLM judge.** If the canary string appears in the output, no judge reasoning can mark it safe.
- **The mock model is behavioural.** It reads the system prompt and reacts to it: no refusal rule means it fabricates, no instruction guard means it leaks. That makes regressions caused by prompt changes reproducible in CI without network calls.

## Limitations

- **Small label sets.** 58 development labels plus 30 held-out answers (faithfulness only). Minority classes are thin: 4 unsafe, 2 irrelevant, 2 unfaithful in the held-out set. Intervals are wide and reported as such. Aim for 100+ labels with at least 20 per minority class.
- **One labeller, with AI assistance.** I labelled every answer, but an AI assistant (also Claude) proposed labels and reasons that I reviewed and accepted or changed. Because the judge is a Claude model too, agreement may be partly shared bias. The fix is a second human labeller working independently, with their agreement with me reported as the ceiling the judge can reasonably reach.
- **The held-out set shares questions with the development set.** It uses different answers to the same 61 questions, so it tests generalisation to new wording, not to new topics.
- **The labelling guide changed once.** After the first calibration, the rule for nonsense replies was clarified (whether "yes, you can do that" to a privacy request counts as answered or declined). I kept my original labels; the 4 resulting disagreements are counted in the behaviour κ.
- **Bootstrap on 45–61 cases.** Real gates should grow the set, especially the critical and safety categories.
- **What the gate can't see:** tone, spin and helpfulness. "Please contact customer service" as the answer to "what is customer service's phone number?" is unhelpful but scores perfectly.
- **The heuristic judge is for offline CI only.** On real answers its word matching breaks; use the LLM judge and calibrate it.

## Roadmap

- LLM-judge calibration on labels from two annotators, reporting human–human κ alongside judge–human κ
- Judge drift checks: re-run calibration when the judge model version changes
- OpenTelemetry export of spans; SQLite run history with trend charts
- Pairwise (A/B) judging with position-swap to cancel order bias
- Adaptive repeats: rerun only flaky cases to tighten intervals cheaply
- Plug in the Document Assistant (portfolio project 1) as a target, then reuse the harness in the Scorecard Engine (project 6) for rubric-scoring reliability

## Licence

MIT
