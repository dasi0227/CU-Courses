# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Solution

### Loop Workflow Design

1. **Initialize the baseline:** Start with a desk-neutral base prompt and an empty list of additional guidelines. Run it once on `check.json` to record the baseline accuracy. For every question, the analyst makes a single call to output a JSON formula and answer, and computes the formula with `calc()` to avoid arithmetic errors.
2. **Check stopping conditions:** At the start of each round, stop early if the current check accuracy has already reached the early-stop threshold, or if the remaining API call budget is not enough to finish the round.
3. **Collect and sample mistakes:** Run the current best instructions on `learn.json` and collect all wrong answers (or reuse the cached mistakes if the previous candidate was not kept). If no mistakes remain, stop early; otherwise, group the wrong questions by question kind and pick a balanced sample round-robin.
4. **Generate candidate guidelines:** Pass the current additional guidelines and the sampled mistakes to the optimizer model. Ask it to infer general calculation rules by question kind and return only an updated bullet list to append to the fixed base prompt.
5. **Validate on the check set:** Score the candidate instructions on `check.json` and log the round's score, keep decision, and instructions to `history.csv`.
6. **Update the best:** Keep the candidate as the new best instructions only if its check accuracy beats the current best by at least the keep margin; otherwise, discard it and keep the previous best. After the loop finishes, return the best instructions and history for final scoring on `test.json`.

```mermaid
flowchart TD
    A["Initialize baseline on check.json"] --> B{"Within rounds, \nbelow early-stop, \nand enough call budget?"}
    B -- No --> Z["Return best instructions"]
    B -- Yes --> C{"Best updated last round?"}
    C -- Yes --> D["Score best on learn.json and Collect mistakes"]
    C -- No --> E["Reuse cached mistakes"]
    D --> F{"Any mistakes left?"}
    F -- No --> Z
    F -- Yes --> G["Sample mistakes round-robin across question kinds"]
    E --> G
    G --> H["generate updated bullet-list rules"]
    H --> I["Score base prompt + candidate rules on check.json"]
    I --> J["Update best instructions"]
    J --> B
```

### Score Progression and Test Results

As shown in the chart below (from `history.csv`), check accuracy starts at 56.0% with the plain baseline prompt, jumps to 87.0% after Round 1, and reaches 99.0% after Round 2, at which point the loop triggers the 98.0% early-stop threshold and finishes in two rounds.

![Check Score per Round](assets/check_score.png)

Using the final kept instructions from Round 2, the analyst achieves **100/100 (100.0%)** on `test.json` (recorded in `results.csv`). The full `improve()` loop uses 462 model calls (out of the 1,500 limit) and completes in 3.9 minutes.

| Stage | Dataset | Score | Kept |
| --- | --- | ---: | :---: |
| Round 0 (Baseline) | `check.json` | 56.0% (56/100) | True |
| Round 1 | `check.json` | 87.0% (87/100) | True |
| Round 2 | `check.json` | 99.0% (99/100) | True |
| **Final Evaluation** | **`test.json`** | **100.0% (100/100)** | — |

### Analysis of Learned Instructions

The loop accurately discovered all four non-obvious house-style conventions of the Harbour Equity Research desk without hardcoding any rules:

- **Change (`change in [item]`):** Identified that Harbour reports one-period changes as signed percentage changes, `((current - prior) / prior) * 100`, rather than raw dollar differences.
- **Growth (`growth in [item]`):** Identified that multi-year growth is computed as annualized compound growth (CAGR), `((end / start)^(1/n) - 1) * 100`, rather than cumulative growth.
- **Share (`as a share of`):** Identified that share changes are reported as percentage-point differences, `((component_current / total_current) - (component_prior / total_prior)) * 100`, rather than relative percentage changes of the share.
- **By how much (`by how much did [item] increase/decrease`):** Identified that these questions expect the raw amount difference in the table's units (with a positive magnitude for stated decreases: `prior - current`), rather than percentages.
- **Average and Ratio:** Both were already handled accurately by `BASE_PROMPT`, so no extra rules were needed.

Checking for potential flaws, the learned rules are clean and general: there are no company-specific rules and no rounding rules that could violate the 0.5% tolerance. Two minor imperfections remain in the wording: (1) the CAGR rule writes the exponent operator as `^` instead of Python's `**` (the analyst still translated it to `**` properly for `calc()`, though `**` would be more exact); and (2) the CAGR formula does not specify how to handle a negative starting value, which could become an edge case on other tables.

```text
Role & Task: You are an analyst at an equity research desk answering numerical questions about a company's annual-report table and notes.

Base Guidelines:
- Read exact row labels, column years, and units from the table and notes.
- Give amounts in the units of the table and percentages as plain numbers (e.g. 12.5 for 12.5%).
- Never round intermediate or final results to fewer than 4 decimal places.


Additional Guidelines:
- For "by how much did [item] increase from [prior] to [current]?", compute the raw amount change as `current_value - prior_value` using the numeric values as displayed; report the amount in the displayed unit convention, not as a percent.
- For "by how much did [item] decrease from [prior] to [current]?", compute the positive amount of decrease as `prior_value - current_value` using the numeric values as displayed; report the positive magnitude for the stated decrease, not a negative sign or a percent.
- Do not apply percent-change, compound-growth, or share-of-change formulas to "by how much did..." questions; those are amount-difference questions.
- For "growth in [item] from [start] to [end]" over multiple annual intervals, compute annualized compound growth as a percent: `((end_value / start_value)^(1/n) - 1) * 100`, where `n` is the number of annual intervals between the start and end periods; do not use cumulative total growth.
- For "change in [item] from [prior] to [current]" over one interval, compute simple percent change: `((current_value - prior_value) / prior_value) * 100`; report the signed percentage, not the raw amount difference.
- For "[component] as a share of [total] change", compute the percentage-point change in the ratio: `((component_current / total_current) - (component_prior / total_prior)) * 100`; do not compute the percent change of the share or the share of the total change.
- Express percent answers in percent units by multiplying the decimal result by 100; keep negative signs for declines and positive signs for increases.
- Use the prior-period value as the denominator for percent change and the start-period value as the base for growth; ratios cancel any source scaling units.
```

### Error Analysis

On `test.json`, the final analyst made **zero mistakes (100/100 correct in `results.csv`)**. To still examine where the final instructions can slip, I inspected the single remaining mistake from Round 2 on `check.json` (where check accuracy was 99.0%, i.e., 99/100):

- **Question (`C007`):** *"What was the change in Income before income taxes from 2017 to 2018?"* (Table values: `2017 = $70.2M`, `2018 = $160.2M`.)
- **Analyst Answer vs. Desk Answer:** The analyst answered `90.0` (`89.99999999999999`), while the desk's correct answer is `128.2051`.
- **Why it happened:** Instead of applying the one-interval percentage-change rule `((160.2 - 70.2) / 70.2) * 100 = 128.2051`, the analyst computed the raw dollar difference `160.2 - 70.2 = 90.0`. In Round 2, the optimizer placed three prominent amount-difference rules for `"by how much did..."` at the very top of `Additional Guidelines`, pushing the `"change in [item]"` percentage-change rule further down. On this single item, the model followed the amount-difference pattern rather than the percentage-change rule below it.
