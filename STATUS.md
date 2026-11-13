# Project status

## Current verified version (2026-11-13)

- The supported end-to-end demonstration command is `python main.py` from the project root. It validates the CSV, refreshes SQLite, runs the named SQL reports, and calls the shared `ab` statistical package.
- The latest run used the local CSV with SHA-256 `5ab54d761fbddcd50de7b88e4eaf7837cba4569474f50c043a4d17ee342c46bd`; it completed with exit code 0. SQL output files were regenerated in `results/`.
- The primary RAW result is `retention_7`: gate_40 − gate_30 = −0.0082013, Bonferroni-adjusted p = 0.00466275. `sum_gamerounds` and `retention_1` were not significant after the three-metric correction.
- The SRM diagnostic assumes 50/50 because the source CSV does not document allocation. Under that assumption p = 0.00860799 at the configured diagnostic threshold 0.001; this is not evidence that allocation was actually designed as 50/50.
- The D1/D7 joint-count table contains 3,599 players with D1=0 and D7=1. Do not describe these fields as a sequential funnel.
- The updated Streamlit page is a read-only viewer for JSON and plots saved by the CLI. It compiles; a prior AppTest run did not return, so no runtime UI test is claimed. Streamlit is optional; the CLI is the verified route.
- Latest complete test run: `68 passed` in the project `.venv`.
- The explanatory paper is still pending. Do not cite figures unless they match the current JSON outputs.

## Earlier implementation inventory (historical)

The notes below describe the project before the current `ab` package became the supported statistical path.

- CSV loading and validation for required columns, missing values, duplicate users, numeric ranges, retention flags, and experiment groups.
- SQLite staging and validated tables, plus three named SQL reports including window-function queries.
- EDA summaries and plots, SRM diagnostics, and RAW, IQR, and Z-Score sensitivity analyses.
- Welch and Student tests, two-proportion Z-test, chi-square audit, Bootstrap intervals and test, effect sizes, and Bonferroni correction.
- Ordinary 95% and Bonferroni-adjusted 98.33% confidence intervals for the three primary metrics; Hedges' g is included in the results table.
- Streamlit interface with charts, scenario selection, and CSV export.
- Optional A/A, power, Welch-versus-Bootstrap, and outlier simulations.

## Data and academic scope

The local checkout currently contains `data/cookie_cats.csv` (90,189 rows) and generated files in `results/`. The dataset and result artifacts are excluded from Git by `.gitignore`, so they may not travel with a source-only checkout. Confirm the CSV source and rerun `python main.py` before citing generated numbers in the course paper. Cookie Cats does not include event timestamps, funnel steps, revenue, or acquisition costs, so calendar cohorts, a complete funnel, LTV, and CAC cannot be calculated from this dataset. Explain this limitation and the chosen North Star metric in the course paper.

The application supports the implementation and analysis sections of the course project. It does not generate the required 25–40 page explanatory paper, source list, presentation, or defense materials.

## Verification

On 2026-11-12, the Bootstrap mean CI and null-centered mean test were made invariant to `batch_size` by using independent random streams for groups A and B. Regression tests cover batch sizes 1, 7, 25, 100, and 1,000, including a supplied RNG for the test. Targeted tests passed (9); the full suite passed (34).

`python main.py` regenerated the core analysis and EDA outputs. The Welch-versus-Bootstrap and outlier simulations were regenerated after the Bootstrap stream change; the A/A and power outputs were left untouched because they do not use the Bootstrap test. Outlier outputs contain 2,000 iterations per scenario and the configured seed. The Claude ZIP was rebuilt on 2026-11-13 and includes the batch-invariant Bootstrap code, regression tests, current results, and the UI handoff. The course DOCX was not modified.

On 2026-11-13, the power-simulation output schema was corrected: zero-effect rows are labeled `FPR`, nonzero-effect rows `Power`, and rejection-rate columns use neutral names. The regression test and full suite pass (35 tests); `python -m compileall -q main.py streamlit_app.py config.py src database` also completes successfully. The Claude ZIP and DeepSeek source bundle were refreshed to include this edit and the new test.
