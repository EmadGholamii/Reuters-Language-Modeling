# Data

## Original Reuters corpus

The university exercise supplies Reuters news documents in CSV form. The input archive contained the following:

| File | Column | Rows |
| --- | --- | ---: |
| train.csv | Text | 8,550 |
| val.csv | Text | 1,069 |
| test.csv | Text | 1,069 |
| sample.csv | Truncated Text | 99 |

The exercise text says the completion file has 100 records; the actual supplied CSV has 99, and its original completion file has exactly 99 corresponding predictions. No extra sample is invented.

The original Reuters text files are not included in this repository because redistribution permission was not established. Place the files from the original course-provided archive in:

```text
data/reuters/
    train.csv
    val.csv
    test.csv
    sample.csv
```

All original input records were inspected. There are repeated documents both within and across the train/validation/test files. The corrected pipeline normalizes case, whitespace and HTML entities solely for exact duplicate detection, with train > validation > test priority, and retains 8,465 / 1,046 / 1,042 documents respectively. Details and target counts are reported in the generated metrics. It does not claim near-duplicate detection.

## Word2Vec and vocabulary

The original experiment requires a local Google News 300-dimensional Word2Vec file and three trained HDF5 models. None was supplied with the project. The corrected code trains Word2Vec on the training text only by default; to use a legitimately obtained Word2Vec-format file, pass `--vectors data/embeddings/your_vectors.bin` (or `--text-vectors` for text format). A full local vector file can be large. The package does not download any models.

The historical vocabulary in `legacy_vocabulary.json` is an exact ordered ID-to-word conversion of the supplied 9,698-token pickle. This is a safe archival JSON, **not** the vocabulary used by the corrected model. The corrected vocabulary is deterministically fitted from cleaned training text with min_count=5 (9,223 entries, including UNK and NUM), and saved with each run/modeled checkpoint. Never mix old and new vocabulary IDs.

## Portable original demonstration

The small `demo/` files contain original fabricated news-style text, not Reuters articles. They allow notebook examples and basic training checks without the university data. Results on them are not Reuters benchmark results.
