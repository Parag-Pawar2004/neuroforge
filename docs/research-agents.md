# AutoResearch: agents that research, plan, experiment and report

Give NeuroForge a dataset. A team of agents works out what kind of problem it is, reads what has worked on problems
like it, turns that evidence into experiments, trains them, reflects on the results, combines the best models, and
writes a cited report. You can watch every step in the **Research** tab, or run it headless:

```bash
neuroforge research data.csv --target label --web --budget 600          # tabular / text classification
neuroforge research pairs.csv --task translation --source akkadian --target english --web --budget 1800
neuroforge research --sample glyphic --web                                # built-in synthetic translation corpus
neuroforge research data.csv --sources claude_web --llm                   # + Claude web search and a Claude critic
```

```python
from neuroforge.agents import run_autoresearch
report = run_autoresearch(df, name="pairs.csv", sources=["playbook", "arxiv", "openalex"], budget_s=900, out_dir="runs/r1")
print(report.final)            # test scores of the final system, the best single model and the baseline
```

## The agents

| agent | does | code |
|---|---|---|
| 🔎 **Analyst** | profiles columns, detects the modality (tabular, text classification, translation), task, target and source columns, notes imbalance, size, missing values, time order and language hints | `agents/card.py` |
| 📚 **Researchers** | one per source, in parallel: turn the dataset card into queries, search, tag each finding with techniques from a fixed taxonomy, and score its relevance | `agents/research.py` |
| 🧭 **Planner** | sums evidence per technique, maps the best-supported *runnable* techniques onto candidate experiments with written rationale and citations, keeps an honest baseline, and lists well-supported techniques it can't run here as recommendations | `agents/planner.py` |
| 🧪 **Experimenter** | leakage-safe split (time-ordered when there's a date), trains candidates within the time budget | `agents/experiment.py` |
| 🤔 **Critic** | after each round, diagnoses overfitting, underfitting, ties and losing to the baseline, then proposes the next round's experiments. Optional Claude critic, whose proposals are validated against the same schema | `agents/critic.py` |
| 🤝 **Ensembler** | tabular/text: greedy ensemble selection (Caruana et al. 2004) on validation. Translation: **MBR consensus**, pooling greedy and epsilon-sampled candidates from every strong translator and keeping, per sentence, the one with the highest average chrF++ against the rest | `agents/experiment.py` |
| ✅ **Evaluator** | scores the test split **once**, at the end, for the final system, the best single model and the baseline | `agents/orchestrator.py` |

Selection only ever uses the validation split, so the reported test numbers aren't tuned on. An ensemble is used only
if it beats the best single model on validation; otherwise the report says so.

## Research sources

| source | what | needs |
|---|---|---|
| `playbook` | curated offline knowledge base (`agents/playbook.json`): 27 findings with links, from tabular deep-learning benchmarks to the Akkadian MT literature and the Kaggle *Deep Past Challenge* write-up | nothing |
| `arxiv` | arXiv API (Atom) | network |
| `openalex` | OpenAlex works search, abstracts and citation counts | network (set `OPENALEX_EMAIL` for the polite pool) |
| `semantic_scholar` | Semantic Scholar Graph API | network; rate-limited without `S2_API_KEY` (the agent paces itself and retries) |
| `claude_web` | Claude with the server-side web search tool (`web_search_20250305`): reads competition write-ups, blogs and papers and returns structured findings | `ANTHROPIC_API_KEY`. Findings whose URL did not appear in the actual search results are dropped |

A source that fails (network blocked, rate limit, no key) is reported in the timeline and the report and skipped. It
never stops the run. Network agents only contact those fixed hosts.

## The Akkadian example: how "consensus ensembles" gets learned rather than hard-coded

For a parallel corpus whose source column looks like transliteration (hyphenated syllables, or a column called
`akkadian`/`transliteration`):

1. The **analyst** tags it `translation`, `transliteration`, `low_resource` and, when the names say so, `akkadian` /
   `ancient_language`.
2. The **researchers** search for "akkadian to English neural machine translation", "low-resource NMT ensemble minimum
   Bayes risk decoding", "byte-level … transliterated text" and "Kaggle MT competition winning solution". Live sources
   return papers such as Gutherz et al. (PNAS Nexus 2023), the ByT5 vs mT5 comparisons and source-based MBR. The
   knowledge base adds the *Deep Past Challenge* lessons: top teams converged on byte-level ByT5 ensembles with
   MBR/consensus selection.
3. The **planner** sees *Transformer encoder-decoder*, *MBR / consensus decoding*, *byte/character-level models* and
   *deep ensembles* at the top of the technique scoreboard. It plans a translation-memory baseline plus two Transformers
   that differ only in source tokenisation (characters vs BPE, because the evidence on that is mixed), and chooses
   **MBR consensus** as the ensemble.
4. The **critic** reads round 1, notices which tokenisation won and that the winner isn't overfitting, and requests
   another seed and a larger version of the winner, which are the voters the consensus needs.
5. The **ensembler** drops weak voters (below 85% of the best validation score) and runs MBR. It uses the consensus only
   if it wins on validation.
6. **Pretrained ByT5 fine-tuning** and **data construction** score highly but can't run automatically here, so they
   appear under *Recommended next steps*, with the evidence.

What runs here is a from-scratch, CPU-sized analogue of the winning recipe. Results on the synthetic corpus are in
[`benchmarks/AGENTS_RESULTS.md`](../benchmarks/AGENTS_RESULTS.md). In the low-resource setting the agents adopted the
MBR consensus (89.5 on test vs 86.2 for the best single model); with more data a single model was near-perfect and the
consensus was correctly not used. The ablation in [`benchmarks/MBR_RESULTS.md`](../benchmarks/MBR_RESULTS.md) shows why
the epsilon-sampled candidate pool matters (+5.0 over the best single model, vs −0.5 for greedy-only voting). On a real Akkadian corpus, expect a large gap to
fine-tuned ByT5, which the report points out.

## Translation stack (`neuroforge.text`)

* `metrics`: corpus **chrF++**, **BLEU** (13a tokenizer, exp smoothing) and their geometric mean, the score used in
  Kaggle's Akkadian competition. These are tested to match sacreBLEU exactly.
* `tokenizers`: characters and lossless byte-pair encoding (SentencePiece-style space markers).
* `seq2seq`: a pre-norm Transformer encoder-decoder with label smoothing, warmup/cosine schedule, early stopping,
  checkpoint averaging, batched greedy and **epsilon sampling**, `mbr_consensus`, `ensemble_translate` and
  `RetrievalBaseline` (translation memory).
* `datasets`: `glyphic_translation`, an **invented** transliteration-style language (hyphenated syllables, case
  suffixes, SOV order, letter formulae). It imitates the *shape* of Old Assyrian letter corpora but contains no real
  Akkadian. `support_tickets` is a 4-class text classification set.

## Honest limits

* Experiments are CPU-sized and from scratch. Pretrained models (ByT5, BERT) are recommended, not run.
* Text classification candidates are linear (TF-IDF word/char, NB-SVM). They are strong on short texts, but not a
  substitute for fine-tuning on long or nuanced text.
* In the browser demo, the agents analyse, research (knowledge base, plus OpenAlex if your browser allows it), plan and
  run tabular MLP experiments. Text and translation plans come with the `neuroforge research …` command to run them in
  Python, and plan review needs the Python app.
* Live sources change over time, so two runs can read different papers. The report lists every source it used.
