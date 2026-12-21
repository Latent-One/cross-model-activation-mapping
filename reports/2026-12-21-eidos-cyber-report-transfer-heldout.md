# Eidos held-out cyber report transfer

## Question

Can a frozen cross-model activation map carry report-specific answer information from Blackfrost Zero-Cool-Mini into Qwen3-0.6B on new cybersecurity report questions?

## Method

The experiment applied a frozen paired Procrustes map from Zero-Cool-Mini block 21's final-token residual activation to Qwen3-0.6B block 24's final-token residual activation. The map had been fitted on 53 CrowdStrike questions, each captured in original and reordered answer-option forms. The held-out evaluation used 44 external questions from 14 reports and 25 additional CrowdStrike questions from three reports. Each answer had to be correct in both option orders.

The report-conditioned donor activation was supplied at inference time. The intervention did not change Qwen's weights. `answer_only` is a control that supplies a Qwen activation associated with the donor-selected answer letter.

## Results

| Cohort | Qwen full report | Mapped donor activation | Donor | Answer-only control |
|---|---:|---:|---:|---:|
| External, 44 questions / 14 reports | 22/44 | 34/44 | 36/44 | 36/44 |
| CrowdStrike, 25 questions / 3 reports | 10/25 | 18/25 | 19/25 | 19/25 |

For external questions, the mapped intervention fixed 14 Qwen errors and broke 2 correct answers, for a net gain of 12. The report-clustered 95% interval for the accuracy difference was +16.1 to +41.9 percentage points. On CrowdStrike questions it fixed 10 and broke 2, for a net gain of 8, with a wide interval from 0 to +80 points.

Across both cohorts, Qwen scored 32/69 with the full report, the mapped intervention scored 52/69, and both donor and answer-only control scored 55/69. The map recovered 24 of 27 questions where the donor was correct and Qwen was wrong. It also broke 3 of the donor's correct answers.

## Interpretation

The measured held-out results show that donor-assisted activation transfer generalized beyond the fitting questions and exceeded shuffled and random controls. The answer-only control matched the donor's correct count in each cohort and outscored the mapped intervention. The mapped intervention did not beat that control on either cohort, so these results do not isolate a benefit from the donor's continuous internal representation beyond its answer choice.

The donor remains required at inference time. This is evidence for a useful donor-conditioned intervention, not a standalone Qwen capability improvement or a demonstrated transfer of reasoning.

## Reproducibility record

- Source implementation: `eidos/soc_heldout.py` in the Eidos repository.
- Run directory: `runs/soc-decision-heldout-01/` in the Eidos repository.
- Evaluation plan SHA-256: `23c0e73509476bfcf29dafa195ce2f1c36c895dbeaad682c6c751c1766e56896`.
- Fitting questions: 53 questions, captured in both answer orders.
- External evaluation eligibility excluded 16 questions with unavailable source PDFs, 2 beyond donor context limits, 4 ambiguous after answer rotation, and 3 lacking a frozen sixth-letter control.
- The full JSON report and per-question activation-derived scores remain in the Eidos run directory. They are not duplicated here because the per-question score files are sizeable and may include source-derived material.
