# Marsh McLennan: Object Extraction from Injury Narratives

Break Through Tech AI Studio, Fall 2026 · Host company: Marsh McLennan

---

### 👥 **Team Members**

| Name           | GitHub Handle                                         |
|----------------|-------------------------------------------------------|
| Daisy Fregoso  | [@dazyfrgso](https://github.com/dazyfrgso)            |
| Gloria Yip     | [@gyip40](https://github.com/gyip40)                  |
| Gigi Rurua     | [@GigiRurua](https://github.com/GigiRurua)            |
| Christine Ng   | [@ChristineNg2027](https://github.com/ChristineNg2027) |
| Bhoomika Gupta | [@BhoomikaGuptaa](https://github.com/BhoomikaGuptaa)  |
| Jacky Jiang    | [@Zhejiej](https://github.com/Zhejiej)                |

---

## 🎯 **Project Highlights**

- Explored all 410,201 records of the 2025 NEISS dataset to decide which fields can be used to extract the object involved in an injury.
- Chose `Narrative_1` (free-text injury description) as the only feature and `Product_1` (the product the NEISS coder recorded) as the label, because Marsh's test set is raw workers' compensation text with no NEISS codes.
- Found that the product name appears in the narrative text for 66% of records (72% once vague labels are excluded), which shows how much of the label can be recovered from the text alone.
- Built a local pipeline with no API costs: GLiNER names the object in the text and a classifier trained on NEISS predicts the product code.

---

## 👩🏽‍💻 **Setup and Installation**

1. **Clone the repository**
   ```bash
   git clone https://github.com/Break-Through-Tech/Marsh-McLennan-1A-object-detection-model.git
   cd Marsh-McLennan-1A-object-detection-model
   ```
2. **Create an environment and install dependencies**
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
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

---

## 🏗️ **Project Overview**

This project is part of the Break Through Tech AI Studio. Marsh McLennan is a global leader in insurance brokerage and risk management. Our goal is to extract the object involved in an injury (a ladder, a knife, a floor) from a short free-text description.

We train and test on hospital emergency department injury descriptions from the U.S. Consumer Product Safety Commission's NEISS database. Marsh will evaluate the final model on anonymized workers' compensation accident descriptions and compare it with their existing object detection model.

Better object extraction helps Marsh find which objects and products drive workplace injuries, which supports injury prevention, lower injury-related costs, and better loss prevention.

| Month | Milestone |
|---|---|
| September | Data exploration and modeling plan |
| October | Model v1 and initial validation |
| November | Model refinement and final evaluation |

---

## 📊 **Data Exploration**

**Dataset:** CPSC National Electronic Injury Surveillance System (NEISS), 2025. 410,201 emergency department visits and 25 columns. Source: https://www.cpsc.gov/Research--Statistics/NEISS-Injury-Data

**Analysis:** [notebooks/milestone1_eda.ipynb](notebooks/milestone1_eda.ipynb)

| Finding | Detail |
|---|---|
| Narrative length | Median 114 characters. 168 narratives are cut off at the 400-character limit and 3,016 are under 40 characters. |
| Clinical shorthand | Narratives use abbreviations such as `YOM`, `DX:`, `C/O`, `S/P`, `PT` and `W/`, and some words are redacted with `*`. These need normalizing. |
| Missing data | There are no true nulls. Blanks are conditional fields, and the real missingness is coded (for example `Location = 0`, `Diagnosis = 71`). |
| Label concentration | `Product_1` uses 767 classes. The top 157 cover 90% of records, and 461 classes have fewer than 100 examples. |
| Vague labels | 22% of records have a label such as "NOT SPECIFIED" or "N.E.C." |
| Label in text | The product name appears in the narrative for 66% of records. |
| Duplicates | 1,861 records share a narrative with another record. These are short formulaic cases, not errors, so we group on text when splitting. |

**Column decisions**

| Decision | Columns |
|---|---|
| Feature | `Narrative_1` |
| Label | `Product_1` |
| Future use | `Age`, `Body_Part`, `Diagnosis`, `Disposition`, `Fire_Involvement`, `Alcohol`, `Drug` |
| Eliminate | `CPSC_Case_Number`, `Treatment_Date`, `Race`, `Other_Race`, `Hispanic`, `Sex`, `PSU`, `Weight`, `Stratum` |
| Undecided | `Location`, `Product_2`, `Product_3` |

**Assumptions and challenges**
- Only the narrative is available at test time, so every other column is limited to analysis and later work.
- The coder's label is not always a word in the text, so exact-match scoring against `Product_1` will undercount correct extractions.
- Narrative style varies by hospital, so splits should group on `PSU`.

---

## 🧠 **Model Development**

Full plan: [reports/model_logic_plan.md](reports/model_logic_plan.md)

Current pipeline (v4):

```
NEISS narrative → preprocessing (src/preprocess.py) → GLiNER names the object (src/extract.py)
               → span rules, keyword and floor fallbacks → object name
NEISS narrative → TF-IDF + linear classifier (src/classify.py) → product code
```

- **GLiNER** extracts the object named in the text, zero-shot.
- **Rules** drop spans that are never the product (people, body parts, places, ground, injury words), fix wording, and fill in common objects and activities when GLiNER finds nothing.
- **The classifier** predicts the NEISS product code. It is trained on the training-fold hospitals only.
- Everything runs locally with no API costs. A full run can be split across machines (`--shard 1/4`), resumes after an interruption, and uses a GPU when one is available (`notebooks/v4_colab_full_run.ipynb`).

**Validation (5,000 narratives, validation-fold hospitals, `python -m src.validate_v4`):**

| System | Micro F1 | Macro F1 | Set match |
|---|---|---|---|
| v3 (Task #2) | 0.765 | 0.529 | 0.810 |
| v4 GLiNER + rules | 0.772 | 0.528 | 0.819 |
| Keyword lookup | 0.853 | 0.592 | 0.907 |
| **v4 classifier** | **0.898** | **0.737** | **0.949** |

**Evaluation metrics:** precision, recall, F1 (micro and macro), and exact match accuracy.

---

## 📈 **Results & Key Findings**

**v4 held-out result:** on the same 3,000 test narratives, the v4 classifier reached micro F1 0.883 and macro F1 0.711, against 0.739 and 0.471 for v3 (paired 95% interval for the micro F1 gain: 0.130 to 0.159). See [v4 validation and test results](reports/v4_validation.md).

**Full run:** the v4 pipeline processed all 410,201 narratives on a Colab T4 GPU in 37.5 minutes (182 rows per second, up from 19 on a CPU) with no failed rows. GLiNER found no object for 5.0% of narratives. See [reports/task11_summary_statistics.md](reports/task11_summary_statistics.md) and [reports/task12_visualization.md](reports/task12_visualization.md).

### Visualizations

![Micro and macro F1 by system](reports/figures/final_eval_comparison.png)

*Held-out test set (3,000 narratives): micro and macro F1 for each model version. The v4 classifier is the final model.*

![Most frequently extracted objects](reports/figures/task12_top_objects.png)

*Most frequent objects across all 410,201 narratives in the v4 full run. Floors, beds and stairs lead, which matches falls being the most common injury.*

![Long tail of extracted objects](reports/figures/task12_long_tail.png)

*A few objects account for most cases, and thousands appear only once. This long tail is why macro F1 trails micro F1.*

**Final held-out evaluation (v3):** On 3,000 narratives from the 11 test-fold hospitals, scored against the NEISS `Product_1` code, the final model (v3) reached micro precision/recall/F1 of 0.77/0.71/0.74, macro F1 of 0.47 (0.76 over the 29 classes with at least 20 cases), and exact-match accuracy of 0.71. Against the v1 baseline, micro F1 rose by 0.15 (95% interval 0.13 to 0.16) and exact match by 0.21. A keyword lookup trained on NEISS codes scored higher (micro F1 0.85), but it predicts codes rather than extracting the object. A review of 50 errors found that about half were sibling codes, mapping issues or defensible alternative answers rather than model mistakes. All scores use NEISS codes as ground truth; no new hand labels were collected for the test set. See the [final evaluation report](reports/final_evaluation.md) for the method, slices, error analysis, and limitations.

**Task #2 (v3 refinement):** On the 25 previously labeled validation cases, strict precision/recall/F1 were 0.85/0.68/0.76, up from the v2 scores of 0.71/0.48/0.57. Lenient F1 increased from 0.76 to 0.89. These are exploratory in-sample results, not a held-out estimate. See [Task #2 model refinement](reports/task2_model_refinement.md) for tuning choices, error analysis, rule diagnostics, and limitations.

---

## 🚀 **Next Steps**

- Merge near-duplicate objects (STAIRS / STEPS, BICYCLE / BIKE) so counts and rankings are not split.
- Improve rare product classes, where macro F1 (0.71) trails micro F1 (0.88).
- Test on sample workers' compensation narratives from Marsh: the classifier learned NEISS wording, so check how it transfers.
- Stretch goal: explore other NEISS fields, including NEISS Work.

---

## 🤝 **Individual Contributions**

| Member | Contributions |
|---|---|
| Daisy Fregoso | _To be added by Daisy_ |
| Gloria Yip | Determine evaluation metrics, examples, and instructions; Create visualization scripts and tests, including long-tail coverage curves, heatmaps, and accuracy comparison charts; Final evaluation write-up |
| Gigi Rurua | Model logic plan (PR #29); v1 extraction pipeline with unit tests; error-pattern analysis; v3 refinement and 256-configuration tuning; full 410,201-narrative GPU run; v4 integration and review |
| Christine Ng | Final evaluation write-up (PR #52); _more to be added by Christine_ |
| Bhoomika Gupta | _To be added by Bhoomika_ |
| Jacky Jiang | _To be added by Jacky_ |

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
- [spaCy 101](https://spacy.io/usage/spacy-101)

---

## 🙏 **Acknowledgements**

Thank you to our Challenge Advisor, Kamraan Kamal (Marsh McLennan), and our AI Studio Coach, Ayush Amberkar.
