# Reuters Language Modeling

An academic NLP project implementing statistical n-gram language models, Word2Vec-based feed-forward neural language models, and autoregressive next-word completion on a Reuters news corpus.

The corrected implementation incorporates train-only vocabulary construction, duplicate-leakage prevention, normalized interpolated Kneser-Ney smoothing, validation-only hyperparameter selection, and reproducible evaluation.

![Corrected statistical language models](results/figures/statistical_perplexity.png)

## Results

The original experiment reported the following test perplexities. These are historical notebook outputs, not rerun or independently verified.

| Historical model | Test perplexity |
| --- | ---: |
| Statistical unigram | 887.22 |
| Statistical bigram | 434.15 |
| Statistical trigram | 166.55 |
| Neural 1-word context | 167.35 |
| Neural 2-word context | 100.42 |
| Neural 3-word context | 63.64 |

Original neural nomenclature was "unigram/bigram/trigram" for 1/2/3 input words. The original weights and Google News vectors are missing. Historical statistical and neural numbers are not a fair head-to-head comparison: vocabulary definitions, target positions, split duplicates, and incomplete-batch handling differ.

### Recomputed statistical results

All supplied documents were inspected and normalized exact duplicates removed. The corrected split contains 8,465 training, 1,046 validation and 1,042 test documents, with a train-only 9,223-token vocabulary. All three models score the same 118,130 held-out test targets.

| Model | Selected parameter | Validation perplexity | Test perplexity |
| --- | ---: | ---: | ---: |
| Unigram | alpha = 0.1 | 546.52 | 544.90 |
| Bigram | D = 0.75 | 102.80 | 102.92 |
| Trigram | D = 0.75 | 66.81 | 66.43 |

These are new measured values with a revised evaluation protocol; do not treat the differences from historical numbers as direct improvements.

### Neural validation run

A separate **limited real-data CPU pilot** trains Word2Vec on the corrected training corpus and evaluates the three feed-forward context lengths with two learning-rate candidates, 2 epochs each, 6,000 training and 1,500 validation/test targets. It verifies the complete training, model selection, checkpoint loading and text-completion workflow, rather than reproducing the 15-epoch original network. The selected 3-word-context pilot checkpoint is bundled. As expected for such a short, small trial, its perplexity is high; see [pilot metrics](results/neural_pilot_metrics.json). Full neural training is supported but was not run here. The executable revision uses PyTorch; the original Keras sources are archived.

## Quick start

Python 3.12 was used for local validation. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

Try statistical fitting on the included small, original fabricated data:

```bash
python -m src.evaluation --data-dir data/demo --min-count 1 --output results/runs/demo
```

Run immediate word completion with the bundled limited pilot:

```bash
python -m src.predict --run-dir models/pilot --sample data/demo/sample.csv --output results/runs/demo_predictions.csv
```

## Reproduce the Reuters experiments

Place your course-provided CSV files in `data/reuters/`. See [data instructions](data/README.md).

```bash
# Complete statistical run
python -m src.evaluation --data-dir data/reuters --output results/runs/statistical

# Limited CPU pilot
python -m src.neural_models --data-dir data/reuters --output results/runs/neural_pilot --pilot

# Full feed-forward training, with validation-based LR selection
python -m src.neural_models --data-dir data/reuters --output results/runs/neural

# Next-word and four-word completion
python -m src.predict --run-dir results/runs/neural --sample data/reuters/sample.csv --output results/runs/completed_sample.csv
```

Full neural training on all word windows with large hidden layers and multiple candidate learning rates is computationally expensive on CPU. Use `--epochs` and `--learning-rates` to configure the experiment. The default local Word2Vec model is fitted only on training documents. To use your authorized existing Word2Vec-format vectors, add `--vectors data/embeddings/your_vectors.bin`. The project does not fetch models. A full corrected neural run and the corrected statistical run share vocabulary and target positions when identical inputs/default preprocessing are used.

The sample file has 99 actual rows. Historical and newly generated limited-pilot predictions are in [results](results/README.md); the word-completion target words themselves are unknown, so there is no verified prediction accuracy.

## Repository

| Path | Content |
| --- | --- |
| `src/` | Shared preprocessing, vocabulary, smoothing, evaluation, Word2Vec, neural training and inference |
| `notebooks/` | Three corrected walkthroughs; original notebooks archived separately |
| `data/` | Input instructions, archival JSON vocabulary and fabricated demo CSVs |
| `models/pilot/` | Small, newly trained selected checkpoint with matching vocabulary |
| `results/` | Historical metrics, new statistical metrics, separate pilot metrics, predictions and plots |
| `docs/` | Methodology and limitations |
| `tests/` | Unit and neural smoke tests |

See [methodology](docs/methodology.md) for formulas, original issues, procedures and limitations. The provided corpus is Reuters news; raw articles and originally supplied university documents are not redistributed. The original student identifiers and full truncated texts are omitted from this public-project package.
