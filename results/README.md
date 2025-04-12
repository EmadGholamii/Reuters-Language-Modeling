# Results and provenance

- `historical_metrics.json` contains the exact original notebook's recorded statistical validation grids and test perplexities, neural test perplexities, and available printed epoch data. No original full model checkpoint was supplied. The old training curves are in `figures/historical/`.
- `statistical_metrics.json` and `figures/statistical_perplexity.png` record the full corrected statistical run on the supplied data after normalized exact deduplication. The test target set contains 118,130 positions.
- `neural_pilot_metrics.json` and `figures/neural_pilot_perplexity.png` record a separate limited CPU experiment, with frozen train-only Word2Vec embeddings, three context sizes, two learning-rate candidates and two epochs for each candidate. The selected model is available in `../models/pilot/`. The full original neural training is not reproduced.
- `vocabulary.json` is the corrected vocabulary shared by the new runs, distinct from the original archival mapping in `../data/legacy_vocabulary.json`.
- `predictions.csv` retains all 99 original historical one-word and four-word prediction columns, using one-based row IDs from the original sample file. No news text is included.
- `neural_pilot_predictions.csv` contains the same 99 row IDs completed using the newly trained limited-pilot checkpoint. These are workflow demonstrations, not verified or high-quality ground-truth matches.

To generate a full three-column completed_sample.csv containing your locally provided source text, run the prediction CLI with your local data, omitting `--omit-text`. The original source has no true missing-word labels. Comparing the historical models, full updated statistical models and limited pilot by raw perplexity would be misleading because their settings, target populations and vocabularies differ.

See [validation record](validation.md) for executable checks.
