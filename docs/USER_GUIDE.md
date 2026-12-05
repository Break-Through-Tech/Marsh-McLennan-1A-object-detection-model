# User Guide

How to run the object-extraction pipeline, what goes in and out, and how to change it. For installation, see Setup and Installation in the [README](../README.md).

## What the pipeline does

Given a free-text injury description, the pipeline returns two answers:

1. **The object named in the text** (for example "LADDER"), from GLiNER plus cleanup rules (`src/extract.py`).
2. **The NEISS product code** (for example 4074, chairs), from a TF-IDF linear classifier (`src/classify.py`).

Both run locally with no API costs.

```
narrative → src/preprocess.py → src/extract.py (GLiNER + rules) → extracted_object
narrative → src/classify.py (TF-IDF + linear classifier)        → predicted_code
```

## Input

A CSV with one row per narrative.

| Column | Required | Notes |
|---|---|---|
| `narrative` | Yes | Free-text injury description. Use `--narrative-column` if yours has another name. |
| `case_number` | No | Copied to the output so rows can be matched back. |

`data/eval/test_set_neiss.csv` (3,000 rows) is a ready-made input.

## Output of `src.extract`

| Column | Meaning |
|---|---|
| `case_number` | Copied from the input, if present |
| `narrative` | The original text |
| `narrative_normalized` | Text after abbreviation expansion (`src/preprocess.py`) |
| `event_text` | The part of the narrative before `DX:`, which is what the model reads by default |
| `extracted_object` | The object, in capitals. `OTHER` means nothing was found |
| `extracted_entity_type` | The GLiNER label that matched (for example `tool`), or the rule that filled it in (for example `rule: floor default`) |
| `extraction_confidence` | GLiNER's score (0 to 1). Blank when a rule filled the answer |

With `--log run.json`, the run also writes statistics: row counts, runtime, rows per second, fallback rate, failed rows, and the top objects.

## Output of `src.classify`

Running `src.classify --input <extractions.csv>` adds:

| Column | Meaning |
|---|---|
| `predicted_code` | NEISS product code |
| `predicted_product` | Product name from the NEISS codebook |
| `classifier_margin` | How far ahead the top code is of the next one. Low values mean the classifier was unsure |
| `gliner_code` | The code that GLiNER's object maps to |
| `agree` | Whether GLiNER and the classifier point to the same product |

## Common commands

| Task | Command |
|---|---|
| Extract from 100 sample narratives | `python -m src.extract --input data/eval/test_set_neiss.csv --sample 100 --output data/processed/sample_extractions.csv` |
| Extract from the full cleaned dataset | `python -m src.extract --output data/processed/extractions_v4.csv --log reports/v4_full_run.json` |
| Split a long run across machines | add `--shard 1/4` (then 2/4, 3/4, 4/4) |
| Train the classifier | `python -m src.classify --train` |
| Add product codes to extractions | `python -m src.classify --input data/processed/extractions_v4.csv --output data/processed/extractions_v4_coded.csv` |
| Validate (5,000 narratives) | `python -m src.validate_v4` |
| Final held-out evaluation | `python -m src.final_eval` |
| Summary tables | `python -m src.summarize` |
| Charts | `python -m src.visualize` |
| Tests | `python -m pytest tests -q` |

Every script prints its full options with `--help`.

## Changing the model

| To change | Option or file |
|---|---|
| GLiNER model | `--model` (default `urchade/gliner_medium-v2.1`) |
| Entity labels GLiNER looks for | `--labels` (default `object,tool,furniture,sports equipment,structure,sport`) |
| Confidence cutoff | `--threshold` (default 0.30; lower finds more objects, with more noise) |
| Text the model reads | `--text-field event` (default) or `--text-field normalized` |
| Speed | `--batch-size` (16 to 32 on a CPU, 64 on a GPU) |
| Cleanup rules, stoplist, fallbacks | `src/extract.py` (`clean_span`, `keyword_then_floor`, `floor_for_falls`) |
| Abbreviation expansion | `src/preprocess.py` |

After any change, rerun `python -m src.validate_v4` and compare with the validation table in the README. Leave the test set alone until the final evaluation.

## Reading the evaluation

- **Micro F1:** pools every case, so common products dominate it.
- **Macro F1:** averages each product class equally, so rare products count as much as common ones. A gap between the two means rare products are harder.
- **Exact match:** the share of cases where the predicted code equals the NEISS code.
- Ground truth is the NEISS coder's `Product_1` code. Some "errors" are a sibling code or a second product in the same narrative. See [reports/final_evaluation.md](../reports/final_evaluation.md) for a review of 50 errors.

## Known limitations

- The model was built on emergency-room text. Marsh's workers' compensation narratives use different wording and still need testing.
- 22% of NEISS labels are vague ("NOT SPECIFIED"), which caps measured accuracy.
- Near-duplicate objects (STAIRS and STEPS) are counted separately.
- A CPU run of all 410,201 narratives takes about 6 hours. Use the Colab notebook for full runs.
