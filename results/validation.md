# Validation record

- Python 3.12: all 9 automated tests passed.
- All three corrected Jupyter notebooks executed successfully (4, 4 and 3 code cells, respectively).
- The complete statistical run evaluated 118,130 held-out target positions for each model.
- The separate limited neural pilot successfully trained all three context configurations, selected the checkpoint using validation perplexity, loaded it and completed all 99 sample rows.
- Both prediction exports contain 99 consecutive row IDs and four-token completions whose first word agrees with the one-word prediction field.

The archived original notebooks were not executed. The original weights and Google News vectors were not supplied; full corrected neural training was not executed. Dependency installation was not tested in a freshly created environment.
