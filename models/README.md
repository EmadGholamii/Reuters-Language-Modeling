# Model checkpoints

The `pilot/` directory contains the selected **newly trained limited CPU pilot** (PyTorch tensor-only state dict, its exact vocabulary, and a JSON architecture/selection manifest). It is supplied exclusively for a reproducible inference demonstration. The original Google News Word2Vec and trained Keras HDF5 models are absent and not reconstructed. The pilot has high perplexity, as expected from the short run and small training subset.

All other candidate checkpoints are recreated by `src.neural_models` and are intentionally excluded from this package. The metrics reference the local candidate filenames produced during training. The pilot checkpoint can be loaded by `src.predict` without training or external embeddings. Store additional local checkpoints under `models/local/` or `results/runs/`.
