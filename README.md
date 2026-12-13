# Marsh McLennan: Object Extraction from Injury Narratives

Break Through Tech AI Studio, Fall 2026 · Host company: Marsh McLennan

---

### 👥 **Team Members**

| Name           | GitHub Handle                                          |
| -------------- | ------------------------------------------------------ |
| Daisy Fregoso  | [@dazyfrgso](https://github.com/dazyfrgso)             |
| Gloria Yip     | [@gyip40](https://github.com/gyip40)                   |
| Gigi Rurua     | [@GigiRurua](https://github.com/GigiRurua)             |
| Christine Ng   | [@ChristineNg2027](https://github.com/ChristineNg2027) |
| Bhoomika Gupta | [@BhoomikaGuptaa](https://github.com/BhoomikaGuptaa)   |
| Jacky Jiang    | [@Zhejiej](https://github.com/Zhejiej)                 |

---

## 🎯 **Project Highlights**

- Built a local pipeline with no API costs that reads a free-text injury description and returns the object involved (GLiNER) and its NEISS product code (a TF-IDF linear classifier).
- On 3,000 held-out narratives from 11 hospitals the models never saw, the final model (v4) reached **micro F1 0.88, macro F1 0.71 and exact-match accuracy 0.88**, up from 0.59 micro F1 for our v1 baseline and 0.74 for v3.
- Ran the full pipeline on all 410,201 records of the 2025 NEISS dataset in 37.5 minutes on a Colab GPU (v2 took almost 6 hours on a laptop), with 0 failed rows. An object was found in 95% of narratives.
- Chose `Narrative_1` (free-text injury description) as the only feature and `Product_1` (the product the NEISS coder recorded) as the label, because Marsh's test set is raw workers' compensation text with no NEISS codes.
- Found that the product name appears in the narrative text for 66% of records (72% once vague labels are excluded), which shows how much of the label can be recovered from the text alone.

---

## 👩🏽‍💻 **Setup and Installation**

**Requirements:** Python 3.12 (3.13 also works; the CI runs 3.12). GLiNER installs PyTorch, so the install is large. A GPU is optional and only matters for a full 410,201-row run.

1. **Clone the repository**
   ```bash
   git clone https://github.com/Break-Through-Tech/Marsh-McLennan-1A-object-detection-model.git
   cd Marsh-McLennan-1A-object-detection-model
   ```
2. **Create an environment and install dependencies**
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   GLiNER installs PyTorch, so the install is large.
3. **Try it on the sample data (no download needed).** The repo includes two small datasets in `data/eval/`:
   - `test_set_neiss.csv`: 3,000 NEISS narratives with their product codes (the held-out test set)
   - `ground_truth_sample_1.csv`: 25 hand-labeled narratives

   Extract objects from 100 of the sample narratives:

   ```bash
   python -m src.extract --input data/eval/test_set_neiss.csv --sample 100 --output data/processed/sample_extractions.csv
   ```

4. **Get the full data.** The full NEISS files are too large for the repo. Follow [data/README.md](data/README.md) to download the NEISS 2025 workbook and convert it to CSV.
5. **Explore the data.** Open `notebooks/milestone1_eda.ipynb` in Jupyter and run all cells. Its last step writes the cleaned dataset (`data/processed/neiss2025_clean.csv`) that the steps below use.
6. **Train the product classifier** (about 5 minutes on a laptop):
   ```bash
   python -m src.classify --train
   ```
7. **Evaluate.**
   ```bash
   python -m src.validate_v4   # 5,000 validation narratives
   python -m src.final_eval    # 3,000 held-out test narratives, writes reports/final_eval_results.md
   ```
8. **Run on all 410,201 narratives.** Use `notebooks/v4_colab_full_run.ipynb` on a Colab T4 GPU (about 40 minutes). On a CPU, `python -m src.extract` works but takes about 6 hours.
9. **Rebuild the summary tables and charts:**
   ```bash
   python -m src.summarize
   python -m src.visualize
   ```
10. **Run the tests:** `python -m pytest tests -q` (the same suite GitHub Actions runs on every pull request).

For inputs, outputs, and how to change the model, see the [User Guide](docs/USER_GUIDE.md).

## Run every command from the repo root.

## 🏗️ **Project Overview**

This project is part of the Break Through Tech AI Studio. Marsh McLennan is a global leader in insurance brokerage and risk management. Our goal is to extract the object involved in an injury (a ladder, a knife, a floor) from a short free-text description.

We train and test on hospital emergency department injury descriptions from the U.S. Consumer Product Safety Commission's NEISS database. Marsh will evaluate the final model on anonymized workers' compensation accident descriptions and compare it with their existing object detection model.

Better object extraction helps Marsh find which objects and products drive workplace injuries, which supports injury prevention, lower injury-related costs, and better loss prevention.

| Month     | Milestone                                                   |
| --------- | ----------------------------------------------------------- |
| September | Data exploration and modeling plan                          |
| October   | Model v1 and initial validation                             |
| November  | Model refinement (v2 to v4), full run, and final evaluation |

---

## ▶️ **Running the Pipeline**

**Extract objects and product codes**

```bash
python -m src.extract --sample 1000                 # GLiNER + rules on a 1,000-row sample
python -m src.classify --train                      # train the product classifier (about 5 min on a laptop CPU)
python -m src.classify --input data/processed/extractions_v4.csv    # add product codes
```

The output, `data/processed/extractions_v4_coded.csv`, has one row per narrative with GLiNER's object (`extracted_object`), the classifier's product (`predicted_code`, `predicted_product`), and an `agree` column showing whether the two point to the same product.

**Full run (all 410,201 narratives).** Leave out `--sample`. This is slow on a CPU, so use `notebooks/v4_colab_full_run.ipynb`, which runs everything on a Colab GPU and saves to Google Drive. `src.extract` can also split a run across machines (`--shard 1/4`, then `--merge`) and resumes after an interruption.

**Reproduce the reports**

| Report                                                                                                             | Command                                                | Needs NEISS data?               |
| ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------ | ------------------------------- |
| EDA ([reports/eda_report.md](reports/eda_report.md))                                                               | `python src/neiss_eda.py`                              | Yes (`data/raw/neiss2025.xlsx`) |
| v4 validation ([reports/v4_validation.md](reports/v4_validation.md))                                               | `python -m src.validate_v4`                            | Yes                             |
| Final held-out evaluation ([reports/final_evaluation.md](reports/final_evaluation.md))                             | `python -m src.final_eval`                             | Yes                             |
| Object summary statistics, Task #11 ([reports/task11_summary_statistics.md](reports/task11_summary_statistics.md)) | `python -m src.summarize --extractions <full-run CSV>` | Yes                             |
| Charts, Task #12 ([reports/task12_visualization.md](reports/task12_visualization.md))                              | `python -m src.visualize`                              | No                              |

---

## 📊 **Data Exploration**

**Dataset:** CPSC National Electronic Injury Surveillance System (NEISS), 2025. 410,201 emergency department visits and 25 columns. Source: https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data

**Analysis:** [notebooks/milestone1_eda.ipynb](notebooks/milestone1_eda.ipynb) and [reports/eda_report.md](reports/eda_report.md)

| Finding             | Detail                                                                                                                                        |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Narrative length    | Median 114 characters. 168 narratives are cut off at the 400-character limit and 3,016 are under 40 characters.                               |
| Clinical shorthand  | Narratives use abbreviations such as `YOM`, `DX:`, `C/O`, `S/P`, `PT` and `W/`, and some words are redacted with `*`. These need normalizing. |
| Missing data        | There are no true nulls. Blanks are conditional fields, and the real missingness is coded (for example `Location = 0`, `Diagnosis = 71`).     |
| Label concentration | `Product_1` uses 767 classes. The top 157 cover 90% of records, and 461 classes have fewer than 100 examples.                                 |
| Vague labels        | 22% of records have a label such as "NOT SPECIFIED" or "N.E.C."                                                                               |
| Label in text       | The product name appears in the narrative for 66% of records.                                                                                 |
| Duplicates          | 1,861 records share a narrative with another record. These are short formulaic cases, not errors, so we group on text when splitting.         |

**Column decisions**

| Decision   | Columns                                                                                                   |
| ---------- | --------------------------------------------------------------------------------------------------------- |
| Feature    | `Narrative_1`                                                                                             |
| Label      | `Product_1`                                                                                               |
| Future use | `Age`, `Body_Part`, `Diagnosis`, `Disposition`, `Fire_Involvement`, `Alcohol`, `Drug`                     |
| Eliminate  | `CPSC_Case_Number`, `Treatment_Date`, `Race`, `Other_Race`, `Hispanic`, `Sex`, `PSU`, `Weight`, `Stratum` |
| Undecided  | `Location`, `Product_2`, `Product_3`                                                                      |

**Assumptions and challenges**

- Only the narrative is available at test time, so every other column is limited to analysis and later work.
- The coder's label is not always a word in the text, so exact-match scoring against `Product_1` will undercount correct extractions.
- Narrative style varies by hospital, so splits should group on `PSU`.

---

## 🧠 **Model Development**

Full plan: [reports/model_logic_plan.md](reports/model_logic_plan.md)

**Final pipeline (v4):**

```
NEISS narrative → preprocessing (src/preprocess.py) → GLiNER names the object (src/extract.py)
               → span rules, keyword and floor fallbacks → object name
NEISS narrative → TF-IDF + linear classifier (src/classify.py) → product code
```

- **GLiNER** extracts the object named in the text, zero-shot.
- **Rules** drop spans that are never the product (people, body parts, places, ground, injury words), fix wording, and fill in common objects and activities when GLiNER finds nothing.
- **The classifier** predicts the NEISS product code. It is trained on the training-fold hospitals only.
- Everything runs locally with no API costs. A full run can be split across machines (`--shard 1/4`), resumes after an interruption, and uses a GPU when one is available (`notebooks/v4_colab_full_run.ipynb`).

**How the model changed**

| Version | Task           | What changed                                                                                     |
| ------- | -------------- | ------------------------------------------------------------------------------------------------ |
| v1      | #4, #7         | GLiNER with base labels; drops people and body parts                                             |
| v2      | #9             | Wider stoplist; defaults to FLOOR for falls with no object found                                 |
| v3      | Milestone 3 #2 | Adds a "sport" label, span cleanup and a keyword fallback, chosen from a 256-setting tuning grid |
| v4      | Milestone 3    | Activity keywords, new span rules, faster batching and GPU support, and the product classifier   |

We also tried a small local LLM (Qwen2.5-1.5B-Instruct) as a fallback. It scored below both GLiNER and the keyword lookup, so we did not adopt it. See [reports/v4_validation.md](reports/v4_validation.md).

The team picked the classifier on these validation results, then scored the test set once.

**Validation (5,000 narratives, validation-fold hospitals, `python -m src.validate_v4`):**

| System            | Micro F1  | Macro F1  | Set match |
| ----------------- | --------- | --------- | --------- |
| v3                | 0.765     | 0.529     | 0.810     |
| v4 GLiNER + rules | 0.772     | 0.528     | 0.819     |
| Keyword lookup    | 0.853     | 0.592     | 0.907     |
| **v4 classifier** | **0.898** | **0.737** | **0.949** |

**Evaluation metrics:** precision, recall, F1 (micro and macro), and exact match accuracy.

---

## 📈 **Results & Key Findings**

**Final held-out evaluation:** 3,000 narratives from the 11 test-fold hospitals, scored against the NEISS `Product_1` code (`python -m src.final_eval`).

| System                    |  Micro P |  Micro R | Micro F1 | Macro F1 | Exact match |
| ------------------------- | -------: | -------: | -------: | -------: | ----------: |
| v1 (baseline)             |     0.71 |     0.51 |     0.59 |     0.43 |        0.51 |
| v2                        |     0.68 |     0.58 |     0.62 |     0.44 |        0.58 |
| v3                        |     0.77 |     0.71 |     0.74 |     0.47 |        0.71 |
| v4 GLiNER + rules         |     0.77 |     0.72 |     0.74 |     0.47 |        0.72 |
| **v4 classifier (final)** | **0.88** | **0.88** | **0.88** | **0.71** |    **0.88** |
| Keyword lookup            |     0.85 |     0.85 |     0.85 |     0.62 |        0.85 |
| Majority class (floor)    |     0.12 |     0.12 |     0.12 |     0.00 |        0.12 |

![Micro and macro F1 by system](reports/figures/final_eval_comparison.png)

- **The classifier is where v4 gains.** It beats v3 by 0.14 micro F1 (95% interval 0.13 to 0.16) and 0.24 macro F1, and beats the keyword lookup by 0.03 micro F1 (0.02 to 0.04).
- **It helps rare and workplace-like products most.** On tools, ladders, doors, glass and machinery (210 cases), micro F1 rose from 0.70 (v3) to 0.85.
- **Object extraction itself barely moved from v3 to v4** (micro F1 0.739 to 0.744). The v4 span rules are close to neutral on NEISS; we kept them because a truck or forklift is often the object in workplace text.
- **Most remaining errors are disagreements with the coder.** In a hand review of 50 classifier errors, 9 were real model mistakes (v3: 22 of 50). The rest named another product in the text, picked a sibling code, or the object was not in the text.

**Full run:** on all 410,201 narratives, GLiNER found an object in 95.0% of cases (v2: 87.2%), and GLiNER's object and the classifier's product agree on 74.3%. FLOOR, BED, STAIRS and BASKETBALL are the most common objects. See [Task #11 summary statistics](reports/task11_summary_statistics.md) and [Task #12 charts](reports/task12_visualization.md).

**Limitations**

- The ground truth is a proxy: NEISS codes record the coder's chosen product, not the object named in the text. No hand labels were collected for the test set, so object-level accuracy is not measured.
- The classifier learned NEISS wording. How it transfers to Marsh's workers' compensation text is unknown; the `agree` column flags cases to check.
- Every system predicts one object per case, but 17.5% of test cases have more than one product code.

**Full run:** the v4 pipeline processed all 410,201 narratives on a Colab T4 GPU in 37.5 minutes (182 rows per second, up from 19 on a CPU) with no failed rows. GLiNER found no object for 5.0% of narratives. See [reports/task11_summary_statistics.md](reports/task11_summary_statistics.md) and [reports/task12_visualization.md](reports/task12_visualization.md).

### Visualizations

![Micro and macro F1 by system](reports/figures/final_eval_comparison.png)

_Held-out test set (3,000 narratives): micro and macro F1 for each model version. The v4 classifier is the final model._

![Most frequently extracted objects](reports/figures/task12_top_objects.png)

_Most frequent objects across all 410,201 narratives in the v4 full run. Floors, beds and stairs lead, which matches falls being the most common injury._

![Long tail of extracted objects](reports/figures/task12_long_tail.png)

_A few objects account for most cases, and thousands appear only once. This long tail is why macro F1 trails micro F1._

**Final held-out evaluation (v3):** On 3,000 narratives from the 11 test-fold hospitals, scored against the NEISS `Product_1` code, the final model (v3) reached micro precision/recall/F1 of 0.77/0.71/0.74, macro F1 of 0.47 (0.76 over the 29 classes with at least 20 cases), and exact-match accuracy of 0.71. Against the v1 baseline, micro F1 rose by 0.15 (95% interval 0.13 to 0.16) and exact match by 0.21. A keyword lookup trained on NEISS codes scored higher (micro F1 0.85), but it predicts codes rather than extracting the object. A review of 50 errors found that about half were sibling codes, mapping issues or defensible alternative answers rather than model mistakes. All scores use NEISS codes as ground truth; no new hand labels were collected for the test set. See the [final evaluation report](reports/final_evaluation.md) for the method, slices, error analysis, and limitations.

Full method, slices, error analysis and limitations: [reports/final_evaluation.md](reports/final_evaluation.md). All tables: [reports/final_eval_results.md](reports/final_eval_results.md).

---

## 🗂️ **Repository Structure**

```
├── data/
│   ├── README.md          how to download and prepare the NEISS data
│   └── eval/              hand-labeled dev cases, labeling instructions, held-out test set
├── notebooks/
│   ├── milestone1_eda.ipynb        EDA; writes the cleaned dataset
│   ├── task5_sample_extraction.ipynb  v1 sample run (Colab, historical)
│   └── v4_colab_full_run.ipynb     full 410,201-row run on a Colab GPU
├── reports/               task write-ups, evaluation tables, per-case results
│   └── figures/           charts used in the reports
├── src/
│   ├── preprocess.py      narrative cleaning shared by the notebook and the pipeline
│   ├── extract.py         GLiNER + rules object extraction (v4)
│   ├── classify.py        TF-IDF + linear product classifier (v4)
│   ├── evaluate.py        v1 scoring on the hand-labeled cases (Task #7)
│   ├── tune.py            label, input and threshold tuning (Milestone 3 Task #2)
│   ├── check_rules.py     checks the fallback rules against NEISS codes
│   ├── validate_v4.py     validation-fold comparison of candidate systems
│   ├── final_eval.py      final held-out evaluation
│   ├── summarize.py       object summary statistics (Task #11)
│   ├── visualize.py       charts (Task #12)
│   └── neiss_eda.py       EDA report and hospital split
├── tests/                 pytest suite, run by GitHub Actions on every PR
└── requirements.txt
```

---

## 🚀 **Next Steps**

- Merge near-duplicate objects (STAIRS / STEPS, BICYCLE / BIKE) so counts and rankings are not split.
- Improve rare product classes, where macro F1 (0.71) trails micro F1 (0.88).
- Test on sample workers' compensation narratives from Marsh: the classifier learned NEISS wording, so check how it transfers.
- Hand-label a test subset (`python -m src.final_eval --make-label-sheet`) to measure object-level accuracy, not just product codes.
- Merge near-duplicate objects (STAIRS / STEPS, BICYCLE / BIKE) and support more than one object per case.
- Stretch goal: explore other NEISS fields, including NEISS Work.

---

## 🤝 **Individual Contributions**

| Member         | Contributions                                                                                                                                                                                                |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Daisy Fregoso  | Narrative preprocessing (PR #13); combined Milestone 1 notebooks and built the hospital-based data split; v1 evaluation script and tests (PR #35); final README and pipeline QA (PR #56)                     |
| Gloria Yip     | Determine evaluation metrics, examples, and instructions; Create visualization scripts and tests, including long-tail coverage curves, heatmaps, and accuracy comparison charts; Final evaluation write-up   |
| Gigi Rurua     | Model logic plan (PR #29); v1 extraction pipeline with unit tests; error-pattern analysis; v3 refinement and 256-configuration tuning; full 410,201-narrative GPU run; v4 integration and review             |
| Christine Ng   | Run EDA on NEISS records and write the summary statistics report; Build the final held-out evaluation pipeline and tests comparing v1–v4; Write the final evaluation report confirming v4 as the final model |
| Bhoomika Gupta    | Ran the refined v2 pipeline on all 410,201 narratives, adding runtime logging and smoke and full run reports with zero failed rows (Task #10); built reproducibility QA checks for the final evaluation artifacts (Task #3); contributed modeling, evaluation, and final presentation materials |                                                                                                                                                                                  |
| Jacky Jiang    | Milestone 1 EDA notebook, data setup instructions, and project README (PR #15, #16, #17, #18); ranked and summarized the objects extracted in the full 410,201-narrative run, with tests (Task #11)          |

---

## 📚 **Documentation**

- [User Guide](docs/USER_GUIDE.md): inputs, outputs, how to run and change the pipeline
- [Data setup](data/README.md)
- [Model logic plan](reports/model_logic_plan.md)
- [EDA report](reports/eda_report.md)
- [v4 validation and test results](reports/v4_validation.md)
- [Final evaluation](reports/final_evaluation.md)
- [Error analysis (Task #8)](reports/task8_error_analysis.md)

---

## 📝 **License**

To be decided with our Challenge Advisor.

---

## 📄 **References**

- [CPSC NEISS injury data and documentation](https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data)
- [GLiNER](https://github.com/urchade/GLiNER)
- [scikit-learn](https://scikit-learn.org/)

---

## 🙏 **Acknowledgements**

Thank you to our Challenge Advisor, Kamraan Kamal (Marsh McLennan), and our AI Studio Coach, Ayush Amberkar.
