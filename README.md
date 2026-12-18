# Drug-Drug Interaction Extraction: Classical ML vs. Transformers vs. LLMs

Given a sentence from a drug label or a biomedical abstract, and two drugs mentioned in it, does the sentence describe an interaction between them, and if so, what kind? This project compares three families of methods on that task, using the **DDI Extraction 2013** corpus. All three methods use the same data, the same official test set and one shared evaluation script.

Each drug pair is labelled *mechanism*, *effect*, *advise*, *int* or *negative*. Scores are micro F1 over the four interaction types on the official test set (5,716 pairs, 979 interactions).

## Results

| Method | Best model | Test micro F1 |
|---|---|---|
| Classical ML: TF-IDF, dependency-path and trigger features | XGBoost | 0.671 [0.642, 0.696] |
| Fine-tuned transformers with entity markers | BioClinical ModernBERT | **0.782** ± 0.044 (mean of 5 seeds) |
| LLM: Qwen2.5-1.5B, zero-shot / few-shot / LoRA | LoRA fine-tuned | 0.743 [0.720, 0.765] |
| Majority-vote ensemble of the three | | 0.803 |

Brackets are 95% bootstrap confidence intervals over test pairs (2,000 resamples).

![Test micro F1 of every model](results/figures/fig1_main_results.png)

### Key findings

- **Both neural methods beat the classical baseline, and the difference is statistically significant.** The ranking between the transformer and the fine-tuned LLM is less clear. The transformer's spread across seeds (0.71 to 0.82) is larger than the gap between the two methods.
- **The neural methods gain the most where the classical model is weakest:** negation (+25 F1 points for the transformer), long sentences (+39) and MedLine abstracts (+28). Bag-of-words and dependency-path features don't capture scope or long-range context.
- **Prompting a small LLM doesn't work for this task without fine-tuning.** Qwen2.5-1.5B scores 0.14 zero-shot and 0.10 few-shot. With LoRA fine-tuning it reaches 0.74.
- **The `int` class is hard for every model.** Of the 106 interactions that all three methods get wrong, 37 are gold `int` predicted as `effect`. The boundary between those two labels in the annotations looks ambiguous.

The full analysis is in [`results/comparison/README.md`](results/comparison/README.md), and the report is in [`docs/report/report_content.md`](docs/report/report_content.md).

## What I built

**Data and evaluation.** I parsed the DDI 2013 XML into one instance per drug pair, with target drugs and other drugs replaced by placeholders. I built a document-level validation split and learning-curve subsets, and wrote one evaluation script that every method is scored with. It computes micro F1, per-label scores and seed means, and checks prediction formats.

**Classical ML** ([`methods/classical/`](methods/classical/README.md))
- scispaCy preprocessing, and five feature groups: sentence TF-IDF, between-drug TF-IDF, dependency path, trigger words and negation, distance and counts
- Logistic Regression, Linear SVM and XGBoost, tuned with 5-fold cross-validation grouped by document, comparing class weighting with downsampling
- a feature ablation and a learning curve

**Fine-tuned transformers** ([`methods/transformer/`](methods/transformer/README.md))
- entity-marker inputs (`[E1] drug [/E1] ... [E2] drug [/E2]`), with the embeddings at the two start markers feeding a linear classifier
- BERT, BioBERT, ModernBERT and BioClinical ModernBERT, trained on Kaggle T4 GPUs with weighted cross-entropy and early stopping, using 3 to 5 seeds each
- markers vs. placeholders, a learning curve, drug-coverage buckets, and a name-swap test for memorization

**LLMs** ([`methods/llm/`](methods/llm/README.md))
- Qwen2.5-1.5B-Instruct with JSON output validated by a Pydantic schema
- zero-shot and few-shot prompting, and LoRA fine-tuning of the same model
- analysis of answer validity, per-label errors, and false alarms on repeated drug mentions

**Cross-method comparison** ([`results/comparison/`](results/comparison/README.md))
- paired bootstrap significance tests at the pair level and the document level
- which methods get each interaction right, results on hard subsets, and error types
- a majority-vote ensemble

## Quick start

| What | Command / file |
|---|---|
| Guided demo (no setup, no data, plain Python 3) | `python demo.py` |
| All unit tests (173) | `python -m unittest tests/test_ddi_project.py -v` |
| Every reported number | `results/master_results.csv` |
| Figures | `results/figures/` |

To reproduce everything:

```
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r methods/classical/requirements.txt
pip install -r methods/transformer/requirements.txt      # GPU needed only for training
pip install -r methods/llm/requirements.txt              # GPU needed only for fine-tuning
pip install pandas matplotlib "numpy==1.26.4"            # keep numpy 1.26 for spaCy
python -m unittest tests/test_ddi_project.py -v
python eval/evaluate.py preds/                           # score every saved run
```

The exact commands for each experiment are in Appendix B of the report and in each method folder's README.

## Repository structure

```
demo.py                 standalone guided tour of the project
tests/                  test_ddi_project.py: all 173 unit tests in one file
data/
  raw/                  official DDI 2013 XML (DDICorpus/) and the BigBio copy used for checks; never edited
  build_instances.py    builds the shared instance files (one row per drug pair)
  processed/            ddi_{train,test}_instances.jsonl, class_counts.json
  make_lc_splits.py     builds the learning-curve subsets
  splits/               validation documents and learning-curve subsets
eval/                   shared evaluation script (evaluate.py) and master-table checker (check_master.py)
methods/
  classical/            classical ML: preprocessing, features, tuning, training, analysis
  transformer/          fine-tuned transformers: training, analysis, Kaggle/Colab notebooks
  llm/                  LLM prompting and LoRA fine-tuning, Colab/Kaggle notebooks
preds/                  one prediction CSV per run (format: docs/predictions_format.md)
results/                master_results.csv, per-method results, comparison/, figures/
tools/                  build_demo_data.py: refreshes the data embedded in demo.py
docs/                   predictions format and the report
```

## Evaluation rules

1. The official test set is used only for final evaluation. All tuning happens on training data.
2. Every reported number comes from the shared script in `eval/`.
3. All methods read the same instance files in `data/processed/`.
4. Model checkpoints and API keys are never committed.

## License

Code is released under the [MIT License](LICENSE). The DDI 2013 corpus in `data/raw/` keeps its own license. See the corpus authors' terms before reusing it.
