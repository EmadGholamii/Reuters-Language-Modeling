# Methodology

## Data integrity and shared preprocessing

Read CSVs and verify their column schema. Normalize HTML entities and case, split into sentences using a deterministic punctuation/blank-line rule, extract words including internal hyphens/apostrophes, and map digit tokens to `<NUM>`. This replaces the original NLTK-dependent, inconsistent tokenization and repairs a syntax error in the original neural notebook. The simple sentence splitter can over-split some abbreviations; results use its consistent behavior across all splits. No pretrained tokenizer is required.

Prevent exact duplicate document leakage using case-folded, whitespace-normalized, HTML-decoded document keys, processed train, validation, then test. Preserve the old split counts and metrics separately. Fit a deterministic vocabulary on training sentences only using minimum frequency 5 and reserved `<UNK>`, `<NUM>`; map rare and held-out/unseen tokens to UNK consistently. The historical pickle used an arbitrary set enumeration and has 9,698 entries; the corrected run has 9,223.

## Statistical language models

Enumerate n-grams directly from complete training sentences using Python windows (no library n-gram, smoothing or perplexity calculators). The original notebook passed precomputed bigram/trigram windows to sentence-level count functions, used unigram counts that included end-of-sentence positions as conditional denominators, and did not correctly implement hierarchical trigram continuation interpolation. Its arbitrary probability floors and inconsistent unknown-word handling could yield distributions that do not sum to one.

The corrected unigram uses a symmetric Dirichlet/additive prior:

```text
P(w) = [C(w) + alpha] / [N + alpha V]
```

For bigrams use interpolated absolute discount Kneser-Ney:

```text
P(w | u) = max(C(u,w)-D,0) / C(u,*) + lambda(u) Pcont(w)
lambda(u) = D * N1+(u,*) / C(u,*)
Pcont(w) = [N1+(*,w) + epsilon] / [N1+(*,*) + epsilon V]
```

Here C(u,*) is the number of outgoing bigrams, not the general token count. N1+ counts distinct observed types. Epsilon = 1e-8 is a symmetric, explicitly normalized prior to keep even an unobserved reserved token positive. Unseen contexts back off to the continuation distribution.

For the trigram use the same discounted/interpolated form with actual trigram counts and outgoing context totals, but its lower-order bigram counts are the number of distinct left contexts of each suffix bigram, followed by continuation unigram probabilities. This implements interpolated Kneser-Ney rather than using a unigram probability in place of the lower-order conditional. Unit tests check normalization of seen and unseen contexts.

For a fair comparison, score **exactly the same target positions** (tokens with at least three preceding words in their sentence) for all statistical orders and neural context lengths. The statistical order 1/2/3 models use 0/1/2 context words, respectively. Tune alpha or discount on validation perplexity and calculate test perplexity only for the selected setting. Perplexity is exp(mean negative log conditional probability). A smaller value means higher average probability of observed words on the same target set/vocabulary; it is not directly classification accuracy.

## Feed-forward neural models

The original neural labels "unigram/bigram/trigram" mean 1/2/3 previous **input** words (thus technically modeling 2/3/4-token windows). The corrected code calls these context lengths explicitly. Word2Vec embeddings trained only on training sentences (or externally supplied authorized vectors) are frozen; context vectors are concatenated and passed into dense layers using ReLU, BatchNorm and dropout. The output is a logit for each vocabulary entry. Optimize sparse cross-entropy with Adam. Sparse integer labels avoid one-hot arrays, and the final incomplete batch is not discarded. BatchNorm's one-example edge case is merged with the preceding batch.

Use deterministic seed and identical sampled target positions across context sizes for the pilot. For the full run, train on all targets and use the original widths (200x2, 400x2, 750x3), 300-dimensional Word2Vec, and 15 epochs per learning-rate candidate by default. Choose both learning rate and best epoch from validation, then test each context's selected checkpoint; choose the overall context by validation, never test. The pilot uses 32-dimensional Word2Vec, two 64-wide hidden layers, two epochs and 6,000/1,500/1,500 train/validation/test targets, and learning rates 0.001 and 0.003. It is an executable real-data smoke experiment, **not** a rerun of the original 15-epoch Google News models.

The original notebook used TensorFlow/Keras; this project preserves its source in the archive but the executable revision uses PyTorch because the available TensorFlow 2.18 and Keras 2.12 packages were incompatible. The mathematical architecture is unchanged. Original pretrained vectors and trained weights are absent, so the exact historical model/predictions cannot be reproduced. The selected new pilot weights are included for immediate inference; run full training locally for larger models.

## Text completion and provenance

Tokenize each truncated text with the same preprocessing, use the last valid sentence and context window, pad short contexts with UNK, and greedily predict 1–4 words (or configurable steps). Mask UNK and NUM for human-readable output where ordinary words exist. Generate autoregressively by feeding each generated word into the next input. The original source includes no reference missing words, so prediction accuracy cannot be verified on sample.csv. Historical and newly generated predicted-word columns are retained with 1-based row IDs, without redistributing the underlying Reuters articles.

The historical test perplexities (887.22, 434.15, 166.55, 167.35, 100.42, 63.64) are recorded, not independently reproduced. They cannot be treated as a fair cross-family comparison because original vocabularies, context positions and batch handling differed, and duplicate leakage may influence metrics. The corrected full statistical and limited pilot neural runs also differ in training/evaluation sample size; no superiority claim is made. Full neural training is available as a command but was not run to completion here.

## References

- Reuters news corpus (course-provided CSV split).
- Kneser and Ney, *Improved Backing-Off for M-gram Language Modeling*, ICASSP 1995.
- Chen and Goodman, *An Empirical Study of Smoothing Techniques for Language Modeling*, ACL 1996.
- Mikolov et al., *Efficient Estimation of Word Representations in Vector Space*, 2013.
- Gensim Word2Vec and PyTorch.
