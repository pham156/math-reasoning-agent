# Final Report

IEEE conference-style final report. Focuses on GRPO and Dr. GRPO, no-RL/SFT/RFT controls, training and reward ablations, longer training, exploration, AIME transfer, paired intervals, the strict grading audit, and test-time selection.

- [PDF](final_report.pdf)
- [LaTeX](main.tex)

Compile `main.tex` with the standard IEEEtran class. Table inputs live in `generated/` (produced by `scripts/paper/prepare_final.py`) and `supplement/` (hand-maintained tables added on December 8, transcribed from `docs/results_compendium/results_ledger.json` and `docs/poster/source_data/`; they supersede the generated method, learning-rate and external-selection tables). Two dense-training vector figures are in `figures/`; raw scratch outputs are not required for compilation. Rerunning `build_final.sh` regenerates only `generated/`.

The report is deliberately narrower than the [results atlas](../results_compendium/completed_results.pdf). The `generated/external_selection.tex` export predates the recovered 512-update MATH-500 consensus cohort; the report uses `supplement/external_selection.tex`, which includes it.

The report compiles to 13 pages. Existing IEEE float/paragraph underfull-box spacing warnings remain; there are no missing assets or unresolved references.

`scripts/paper/build_final.sh` regenerates evidence and figures before compilation and therefore requires the original saved studies, isolated runtimes and Tectonic. For editing the included manuscript without that evidence, compile the supplied LaTeX directly instead.
