# Keeping LLMs Current: From NLP to Agentic Search on Serie A

> "Who coaches the team directly above Cremonese in the Serie A table right now?"

A language model stops learning at a fixed date, so on its own it cannot answer. This project compares seven ways to
help it, from no search at all to an agent that runs its own searches: 120 questions about Serie A, each asked at two
dates, t0 = 1 September 2025 and t1 = 25 May 2026, with English Wikipedia as it was on that day.

Final project work of Alexandre Benjamin Cambier, Master in Business Analytics and Data Science, POLIMI Graduate School
of Management, 2025–2026.

| [Slides](https://alexcambier.github.io/seriea-agentic-search/defence/) | [Interactive page](https://alexcambier.github.io/seriea-agentic-search/interactive/) |
|:---:|:---:|
| [<img src="docs/defence/previews/cover.png" alt="Keeping LLMs Current: the first slide" width="420">](https://alexcambier.github.io/seriea-agentic-search/defence/) | [<img src="docs/interactive/preview.png" alt="Seven Systems Compared: the seven systems answer the same question" width="420">](https://alexcambier.github.io/seriea-agentic-search/interactive/) |
| The thesis defence in 20 slides | One question through all seven systems, step by step |

**Contents:** [Main results](#main-results) · [The seven systems](#the-seven-systems) ·
[The questions](#the-questions) · [What is in this repository](#what-is-in-this-repository) ·
[Run it yourself](#run-it-yourself)

## Main results

![Accuracy against cost and time for the seven systems: the three agents are the most accurate](results/figures/5_all_systems.png)

1. **Searching keeps the answers current.** On questions about now, the model alone gets 0% right. Naive RAG gets about
   30%, and the best agent reaches 92.5% in May.
2. **Two facts in a chain need more than one search.** On these questions the pipelines with fixed steps get at
   most 16.3% right, the agents at least 67.5%.
3. **A vector index makes the agent cheaper and faster, not provably more accurate.** S4 costs about half as much as S5
   and is 2.3 times as fast; the 5.4 points between them are not significant after correction.
4. **The season trap.** In September the agents often gave last season's answer as if it were current: S4 gets 50% right
   on questions about now, against 92.5% in May.

All the numbers, with their 95% intervals, are in [results/report.md](results/report.md).

## The seven systems

| | System | How it answers | Right answers | Cost per 100 | Median time |
|---|---|---|---:|---:|---:|
| **S0** | Closed book | The LLM answers from memory, without searching | 0% | $0.05 | 1.3 s |
| **S1** | Classical NLP | A keyword search, then a small model underlines the answer (no LLM) | 4.6% | $0.00 | 0.2 s |
| **S2** | Naive RAG | One search by meaning, then the LLM answers from what it found | 22.1% | $0.24 | 1.7 s |
| **S3** | Advanced RAG | Both searches together, only the right season, the best passages first | 46.3% | $0.26 | 6.5 s |
| **S4** | Agentic RAG | The LLM searches by meaning as many times as it needs | 79.6% | $1.09 | 2.9 s |
| **S5** | Agentic search | The same agent, searching by keywords | 74.2% | $2.11 | 6.8 s |
| **S5+** | Agentic search + tables | S5 that can also read the official league tables | **86.3%** | $1.70 | 6.5 s |

Over all 120 questions at both dates. The LLM is Claude Haiku 4.5; Claude Sonnet 5 grades the answers.

## The questions

There are 40 of each type:

| Type | What it asks | Example | 1 Sep 2025 | 25 May 2026 |
|---|---|---|---|---|
| Static | The 2024–25 season, already over | Which team finished 18th in Serie A in 2024-25? | Empoli | Empoli |
| Dynamic | The season as it stands | Who is the head coach of Fiorentina right now? | Stefano Pioli | Paolo Vanoli |
| Multi-hop | Two facts in a chain | Who coaches the team directly above Sassuolo in the Serie A table right now? | Marco Baroni | Kosta Runjaić |

## What is in this repository

| Folder | What is inside |
|---|---|
| [code/](code/) | The seven systems, the experiment and the report |
| [data/](data/) | The Wikipedia pages at the two dates, the official matches and the questions |
| [results/](results/) | Every answer, the report and the figures |
| [docs/](docs/) | The slides and the interactive page |

<details>
<summary>The files in code/ and results/</summary>

In code/:

- systems.py: the seven systems, each answering a question at t0 or t1
- experiment.py: the commands run and repeat (the systems answer) and evaluate (the judge grades the answers,
  then the results are written in results/)
- report.py: results/answers.tsv and the sections of results/report.md, with the statistics they use (the 95%
  intervals, the kinds of wrong answer)
- figures.py: the five figures of Chapter 6
- app.py: a web page to try the systems

In results/:

- Everything lands in results/: answers.jsonl and repeat.jsonl (the answers), report.md, answers.tsv (every
  answer, one line per question and date) and figures/ (PNG and PDF).
- report.md gives the main results of the thesis: Tables 6.1 and 6.2, the comparisons of Table 4.3, the wrong
  answers and the repeat. Percentages and differences in points have one decimal, rounded half away from zero (62.5, −5.4, 25),
  and each difference is followed by its 95% interval as [a, b].

</details>

## Run it yourself

### 1. Set up

You need Python 3.12. Run every command from the project folder, the one with this README.

```
python -m venv .venv
.venv/bin/pip install requests==2.34.2 beautifulsoup4==4.15.0 lxml==6.1.3 pandas==3.0.6 pyyaml==6.0.3 \
    anthropic==1.8.0 bm25s==0.3.11 sentence-transformers==6.1.0 transformers==5.17.0 torch==2.14.0 \
    numpy==2.5.3 matplotlib==3.11.2 gradio==6.28.0
```

The first run downloads three small models from Hugging Face into ~/.cache/huggingface; after that they work offline.

Put the API keys in a file named .env in the project folder (.gitignore keeps it out of git). Each key needs
`export` in front of it, or Python will not see it:

```
export ANTHROPIC_API_KEY=...      # steps 4 and 5
export FOOTBALL_DATA_TOKEN=...    # only to download the matches again (step 2)
```

Then run `source .env` once in each new terminal, before the steps below.

### 2. Run the experiment

Steps 1-3 are already done and their output is in data/: the experiment starts at step 4.
Step 1 needs the pages to download, named as in data/wikipedia/pages.tsv (a club, or a title like "2025-26 Serie A").

```
.venv/bin/python data/wikipedia/extract.py Atalanta     # 1. a Wikipedia page at t0 and t1 -> data/wikipedia/t0, t1
.venv/bin/python data/matches/download.py               # 2. official matches -> data/matches/matches.tsv
.venv/bin/python data/questions/make_questions.py       # 3. questions -> data/questions/questions.yaml
.venv/bin/python code/experiment.py run --sample 10     # 4. a quick check: 10 questions (a few minutes)
.venv/bin/python code/experiment.py run                 #    every system answers every question
.venv/bin/python code/experiment.py repeat              #    20 questions again, to see how much the answers change
.venv/bin/python code/experiment.py evaluate            #    an LLM grades the answers -> results/
.venv/bin/python code/app.py                            # 5. a web page to try the systems: http://127.0.0.1:7860
```

<details>
<summary>Good to know before a full run</summary>

- Each answer is saved as soon as it is ready, and a run skips the answers already saved: the full run does not
  ask the 10 questions of the quick check again, and a run that stops continues from where it stopped.
- Each system answers several questions at a time (WORKERS in code/experiment.py, sized for the account's limit
  of 500,000 input tokens per minute). If "Retrying request" lines appear often, add `--workers 1` to answer
  one at a time. The seconds of an answer include any wait before a retry.
- Run evaluate after run and repeat have finished: the comparisons of report.md need every answer.
- The first evaluate also measures how long the search indexes take to rebuild (several minutes) and keeps the
  seconds in results/index_times.json: delete it to measure them again.

</details>
