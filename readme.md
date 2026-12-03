# ComplaintLens: Routing and Theme Discovery in Consumer Finance Complaints

Text Mining & Search project, University of Milano-Bicocca, A.Y. 2026/27
Team: Abdul Sami (data, pre-processing, Task 1) and Fatemeh Baghchei (Task 2) · Instructors: Prof. Marco Viviani, Stefano Molari

Banks receive thousands of written complaints, and each one has to reach the right team. Using about 89,000 real complaints from the US Consumer Financial Protection Bureau (CFPB), we look at two text-mining tasks:

1. **Complaint routing (text classification):** assign each complaint to its financial product.
2. **Complaint themes (topic modeling):** discover what customers complain about, without labels.

For each task we compare a **sparse baseline** with a **dense, embedding-based alternative**, using separate train / validation / test data.

## Main results

| Task 1: routing (test set, 12,021 complaints) | Macro-F1 (95% CI) | Accuracy |
|---|---|---|
| **TF-IDF + Logistic Regression** | **0.874** (0.868–0.881) | **0.888** |
| Sentence embeddings (all-MiniLM-L6-v2) + Logistic Regression | 0.845 (0.839–0.852) | 0.860 |

| Task 2: themes (best k by NPMI coherence) | k | Coherence | Diversity | NMI with products |
|---|---|---|---|---|
| LDA | 20 | 0.207 | 0.68 | 0.296 |
| **Embedding topics** (K-Means + class-based TF-IDF) | 10 | 0.208 | 0.67 | **0.454** |

What we learned:

- **The simple model won.** TF-IDF beat the sentence embeddings on every product, and the confidence intervals do not overlap. Product-specific words (escrow, overdraft, collector) and company names are strong clues that a general sentence model compresses away.
- **Template letters leak into the test set.** 11% of the sampled complaints were exact copies, and after removing them 9.7% of the test complaints were still near-copies (TF-IDF cosine ≥ 0.90) of a training complaint. For credit reporting it was 39%. Leaving them in made TF-IDF look 1.1 points better (0.885 instead of 0.874).
- **Hard pair:** credit reporting and debt collection. Many debt complaints are about a debt on the credit report, and the consumer picks the label, so some errors are really ambiguous labels.
- **Themes:** both topic models reach the same coherence, but LDA needs 20 topics (some built around company names), while 10 embedding topics are readable and match the products much better: identity theft, inaccurate report items, card disputes, card fees, late payments, debt validation, mortgage modification, escrow and insurance, bank deposits, and legal language.

## Files

| File | Content |
|---|---|
| `ComplaintLens.ipynb` | The whole project: data, pre-processing, exploration, both tasks, results, discussion |
| `requirements.txt` | Pinned library versions |
| `data/raw/` | Put the archive CSV files here (not included: download them, see below) |
| `results/` | Created by the notebook: metrics (CSV/JSON), error samples and figures |

## Dataset

- **Source:** CFPB Consumer Complaint Database, <https://www.consumerfinance.gov/data-research/consumer-complaints/>
- **Important:** the CFPB stopped publishing complaint narratives in August 2026, so the current export (`complaints.csv.zip`) and the API no longer contain the text. We use the official **narratives archive** (complaints received up to 14 August 2026): <https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/>
- **Files used (2023–2024):** `CCDB_Export_4` (Nov 2022–Aug 2023) to `CCDB_Export_8` (Nov–Dec 2024). Download the five ZIPs, extract them and put the CSV files in `data/raw/`. Do not open them in Excel (it truncates at 1,048,576 rows).
- **Use:** public data from a US government agency. Narratives are published with consumer consent, and personal information is masked (`XXXX`).
- **Subset used:**
    - complaints with a narrative, received in 2023–2024, at least 20 words, from the 5 most frequent products (1,179,904 complaints, 79% of them credit reporting);
    - **20,000 per product** (100,000), close to the size of the smallest product (mortgage, 24,762);
    - 11,262 exact duplicate texts removed → 88,738 complaints;
    - stratified 70/15/15 split (seed 42): 62,116 / 13,311 / 13,311;
    - near-duplicates of training complaints (TF-IDF cosine ≥ 0.90) removed from validation and test → 62,116 / 12,089 / 12,021.

  Everything is defined in the notebook's configuration cell and documented in `results/data/data_card.json`.

## How to run (local machine)

Requires Python 3.10 or newer (we used 3.13 with Anaconda), about 8 GB RAM and about 10 GB free disk for the raw CSV files. A GPU is not needed.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab                      # open ComplaintLens.ipynb
```

1. **Installation check:** set `SMOKE_TEST = True` in the configuration cell and *Run All*. It runs on a small **fake** dataset in seconds; never report those numbers.
2. **Real run:** set `SMOKE_TEST = False`, put the archive CSV files in `data/raw/`, and *Run All*.
    - The data step reads the CSV files in two passes (about a minute and a half on our laptop); the splits are saved and reused.
    - Sentence embeddings are computed once and cached in `data/processed/cache/`. This is the slowest step on a CPU.
    - LDA takes several minutes per number of topics.
3. After the data step, check the product-names table. If one product appears under two names, add both to `product_merge` and run again.
4. To try a smaller or larger sample, change `per_class` in the configuration cell (our first runs used 4,000).
5. Optional zero-shot test: set `CONFIG["classification"]["zeroshot"]["enabled"] = True` (downloads ~1.6 GB; slow on a CPU).

## Method in brief

- **Pre-processing per model:**
    - all models: remove CFPB redaction masks;
    - TF-IDF and LDA: lowercase, stopwords (negations kept), lemmatization;
    - embeddings: raw cleaned text.
- **Task 1:** TF-IDF (unigrams + bigrams, 301,337 features) + Logistic Regression (baseline) vs sentence embeddings (`all-MiniLM-L6-v2`, 384 dimensions) + Logistic Regression. C is tuned on validation; the test set is used once. Metrics: macro-F1 (main) with a 95% bootstrap interval, accuracy, confusion matrices, error samples.
- **Task 2:** LDA on word counts (baseline) vs embedding topics: K-Means on sentence embeddings + class-based TF-IDF keywords (the BERTopic idea). The number of topics (5, 8, 10, 15, 20) is chosen by coherence (C_v, or NPMI without gensim) on validation texts; we also report topic diversity and NMI/ARI against products on test.
- **No leakage:** every vocabulary, IDF and model is fitted on train only; exact duplicates are removed before splitting and near-duplicates of training complaints are removed from validation and test (section 1.1); section 4.5 measures their effect on the test score.

## How it meets the course requirements

| Requirement (TM&S Project Instructions 2026/27) | Where in the notebook |
|---|---|
| Two core tasks | Sections 4 (classification) and 5 (topic modeling) |
| Pre-processing only when appropriate, justified per model | Section 2 |
| Several representations, justified | TF-IDF / word counts vs sentence embeddings |
| Baseline vs meaningful alternative | 4.1 vs 4.2; LDA vs embedding topics |
| Appropriate metrics | Macro-F1; coherence, diversity, NMI/ARI |
| Separate training / model selection / evaluation | 70/15/15; C and k chosen on validation; test once |
| Documented subset | Section 1 + `data_card.json` |
| Critical discussion | Section 7 + error files + near-duplicate analysis (1.1, 4.5) |
| Reproducibility, versions | Fixed seed; `requirements.txt`; Section 8 |

## Our environment

Python 3.13.5, numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, NLTK 3.9.1, matplotlib 3.10.7, sentence-transformers 5.5.0, transformers 5.8.1, torch 2.12.0 (CPU). gensim was not installed, so coherence is NPMI.

## External resources

- **Models:** `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0); optional `facebook/bart-large-mnli` (MIT).
- **Libraries:** scikit-learn, gensim (optional), NLTK, sentence-transformers, transformers, pandas, matplotlib.
- **Methods:** LDA (Blei et al., 2003); Sentence-BERT (Reimers & Gurevych, 2019); c-TF-IDF / BERTopic (Grootendorst, 2022); NPMI (Bouma, 2009); C_v coherence (Röder et al., 2015).
