# A map from Zero-Cool-Mini scored 34 of 44. The letter scored 36.

Dec 21 2026, with the score files, hidden states, and frozen map added Dec 23. Recount: [`experiments/cyber_report_transfer/recount.py`](../experiments/cyber_report_transfer/recount.py). Run files: [`results/cyber_report_transfer`](../results/cyber_report_transfer). Every count, fixed/broken pair, and report-clustered interval below is printed by that script from the score files. It exits if it disagrees with `report.json`.

## Short version

On 44 new cybersecurity-report questions, Qwen3-0.6B scored 22 when it read the report and 13 when it did not. Writing a frozen map of Zero-Cool-Mini's hidden state into that report-free Qwen run scored 34. Zero-Cool itself scored 36. A control that carries only the letter Zero-Cool picked, with no per-question hidden state, also scored 36.

The harness decision on this panel is `inconclusive`. The mapped run fixed 0 of the letter control's answers and broke 2. The report-clustered 95% interval for that difference is −15.4 to 0.0 percentage points. The reasons stored in the report are `No net gain vs answer_only` and `No donor-only recovery gain vs answer_only`.

A second panel, 25 CrowdStrike questions from 3 reports, is a separate result. There the map scored 18, and both Zero-Cool and the letter control scored 19. Its interval against Qwen-with-the-report starts at 0, and its decision is also `inconclusive`. An earlier short note on this page added the two panels into 32 of 69, 52 of 69, and 55 of 69. Those sums are not a result of this run.

The map was right on 0 questions where Zero-Cool was wrong, on both panels.

## What was asked

Can a frozen cross-model map carry report-specific answer information from Blackfrost Zero-Cool-Mini into Qwen3-0.6B on cybersecurity report questions the map never saw?

The producing code is `eidos/soc_decision.py`, `eidos/soc_heldout.py`, `eidos/soc_localize.py`, and `eidos/soc_platos_key.py` in the Eidos repository. This repo stores the frozen outputs and a recount. It does not store the source PDFs or the question text.

## Models and the site

| | Zero-Cool-Mini | Qwen3-0.6B |
|---|---|---|
| Weights | `Blackfrost-AI/Zero-Cool-Mini` | `Qwen/Qwen3-0.6B` |
| Revision | `4e633872bc158a4d76b083ce7ec6d105ea9318f337a2be114ef23a61d368191e` | `c1899de289a04d12100db370d81485cdf75e47ca` |
| Dtype | torch.bfloat16 | torch.bfloat16 |
| Hidden size | 2304 | 1024 |
| Text blocks | 24, looped | 28 |
| Prompt | `inkling-direct-v1` | `classify-v1` |
| Stack | transformers 5.24.0, torch 2.11.0+cu130 | same |

Zero-Cool's text config loops blocks 6 through 17 three times (`core_start` 6, `core_end` 18, `num_passes` 3). The donor spec records 48 decoder visits: blocks 0–5 once (6), blocks 6–17 three times (36), blocks 18–23 once (6). The capture is block 21, the 46th of those 48 visits, at the last input token, checked against block 22's input. The stored site string is `24/residual/decision` and `donor_block` is 21.

Qwen's write target is the residual output of layer index 24, the 25th of its 28 layers, at the last token of the report-free prompt. The intervention replaces that residual. A pre-hook on the next layer checks that the written vector arrived. Qwen's weights do not change.

A Qwen-only search on the 53 fit questions ranked `24/residual/decision` first in `localize/selection.json`: 21 correct, 9 restored from the report-free misses, 4 broken. On the 53 validation questions the same write-back of Qwen's own state scored 19 of 53, tied with Qwen reading the report. That search's decision is `inconclusive`, because every report-level interval included zero. The cross-model run then kept this site.

## How the map was fit

Both models read the report while the map was fit. The training pairs are last-token states, donor block 21 and Qwen residual block 24, for 53 CrowdStrike questions in both option orders: 106 rows.

The fit reports are `alpha-spider` (11), `csa-240065` (15), `csit-23234` (7), `ow2022` (5), `partyticket` (6), and `prophet-weblogic` (9).

The selected arm is `paired`: one orthogonal rotation from the SVD of the centered cross-covariance, one scale `||Y|| / ||X||`, and the two means. The projection is `b + scale * ((x - a) @ rotation)`. The stored scale is 4.315959, the rank is 105, and the row count is 106. The map file is `results/cyber_report_transfer/fit/maps.npz`, SHA-256 `591eb7bd5f400b52b18b634b0a77ae6a6946cde8df567c940231eab84ae0b56e`. `frozen.json` records that same hash.

At intervention time only Zero-Cool sees the report. Qwen sees the question and the options. The donor state is projected and written into Qwen.

The letter control, `answer_only`, does not read a per-question donor state at inference. It writes the centroid of the Qwen training states on rows where Zero-Cool uniquely chose that letter. Those row counts are `letter_support` `[34, 26, 13, 27, 6]`, and they sum to 106, so every fit row had one winning donor letter. `mean` writes the average of all 106 Qwen training states. It scored 0 on every panel below.

The two shuffled maps, seeds 101 and 211, derange which Qwen state is paired with which donor state and keep both orders of a question together. The two random arms are size-matched random edits. Every stored edit norm in the score files is finite and greater than 0. The recount checks that.

A validation freeze, scored before the held-out panels and marked `test_scored: false`, used 53 other CrowdStrike questions from 5 reports: `csa-240445` (16), `gtr2022` (13), `gtr2024` (7), `sidoh-wizard` (6), `thr2023` (11). Its decision was already `inconclusive`, for the same two reasons. Paired scored 34 of 53 there. The letter control and Zero-Cool scored 38.

## How a question counts as right

A question counts only when the gold option's score is strictly above every other option in both presentations. The second presentation is a cyclic shift of option positions by `1 + int(sha256(question_id)[:8], 16) % (n - 1)`. That shift is never zero, and it does not look at the labels. The gold index in each score file is the correct option's position after that shift.

The 95% intervals resample whole reports, not questions: 5,000 draws, seed 1729, the same resample as the harness. With 14 reports on the external panel and 3 on the CrowdStrike panel, the second interval is wide.

The held-out plan was fixed before any of these predictions. Its SHA-256 is `23c0e73509476bfcf29dafa195ce2f1c36c895dbeaad682c6c751c1766e56896`, which is the `plan` field in `heldout/report.json`. Eligibility dropped 16 questions whose source PDF was unavailable, 2 beyond the donor context limit (`0fHE8VjB`, `27FAXV1W`), 4 ambiguous after the rotation, and 3 with more than five options and no frozen sixth-letter control. The primary panel is `external`. The plan says no result gates the other panel.

## External panel, 44 questions, 14 reports

Publishers: CISA 14, IC3 30. Reports and question ids are in `cohorts.json`. No fit or validation question id, report id, or question text is in this panel.

| Arm | What Qwen received | Correct |
|---|---|---:|
| `full` | Qwen read the report | 22/44 |
| `bare` | Question and options only | 13/44 |
| `native` | Qwen's own full-report state, written into the bare prompt at the same site | 22/44 |
| `donor` | Zero-Cool's own letter scores. Qwen is not involved | 36/44 |
| `paired` | The mapped Zero-Cool state | 34/44 |
| `answer_only` | The Qwen centroid for Zero-Cool's letter | 36/44 |
| `mean` | The average of every training Qwen state | 0/44 |
| `shuffled_101`, `shuffled_211` | Maps fit on deranged pairs | 15/44 and 7/44 |
| `random_101`, `random_211` | Random edits of the paired edit's size | 12/44 and 13/44 |

`native` matched `full` on the same questions, not only the same count.

| Paired against | Fixed | Broke | Net | 95% interval |
|---|---:|---:|---:|---|
| `full` | 14 | 2 | +12 | +0.1613 to +0.4194 |
| `bare` | 22 | 1 | +21 | +0.2759 to +0.6053 |
| `donor` | 0 | 2 | −2 | −0.1538 to 0.0000 |
| `answer_only` | 0 | 2 | −2 | −0.1538 to 0.0000 |
| `shuffled_101` | 20 | 1 | +19 | +0.2083 to +0.5593 |
| `shuffled_211` | 28 | 1 | +27 | +0.3529 to +0.7647 |
| `random_101` | 23 | 1 | +22 | +0.2917 to +0.6324 |
| `random_211` | 22 | 1 | +21 | +0.2759 to +0.6053 |

Zero-Cool was right and Qwen-with-the-report was wrong on 16 questions. The map recovered 14 of those 16. The letter control recovered all 16. Qwen-with-the-report was right and Qwen-without-it was wrong on 10 questions. The map recovered 9, and so did the letter control.

By publisher: CISA, paired 11 of 14, full 6, bare 4, donor 11, letter 11. IC3, paired 23 of 30, full 16, bare 9, donor 25, letter 25. The two breaks against the letter are both in IC3.

`full_report_gain_supported` is true on this panel: the interval against `full` starts above 0. That flag is about beating Qwen-with-the-report. It is not the harness decision. The decision stays `inconclusive` because the map did not beat the letter.

## One question

IC3 report `240215`, question `pUFWyeaL`: "Which vulnerability is exploited by Warzone RAT via phishing email?"

- A) CVE-2017-8570, CVE-2017-11882, CVE-2018-0802
- B) CVE-2017-11881, CVE-2018-0801
- C) CVE-2017-8571, CVE-2018-0803
- D) CVE-2017-11883, CVE-2018-0804

The gold letter is A. In the original order the gold index is 0. After the rotation it is 3, so the correct option had to win in the last slot as well.

| Arm | Original order, gap at A | Rotated order, gap at the correct slot | Counts |
|---|---:|---:|---|
| `full` | −3.875 | +4.500 | no |
| `paired` | +5.000 | +4.125 | yes |
| `answer_only` | +2.750 | +3.250 | yes |
| `donor` | +23.143 | +18.115 | yes |
| `shuffled_101` | +2.500 | −0.750 | no |

Qwen reading the report lost the original order to option D. The mapped state and the letter centroid both picked the gold option in both orders. This question is one of the 14 the map fixed relative to `full`, and it is also one the letter fixed. The scores are in `heldout/external/test/pUFWyeaL.json`.

## CrowdStrike panel, 25 questions, 3 reports

This panel was drawn from the same benchmark family as the fit, from reports that were not in the fit or the validation freeze: `csit-23111` (6), `csit-23333` (14), `doppelpaymer` (5). It is not added to the 44.

| Arm | Correct |
|---|---:|
| `full` | 10/25 |
| `bare` | 5/25 |
| `native` | 10/25 |
| `donor` | 19/25 |
| `paired` | 18/25 |
| `answer_only` | 19/25 |
| `mean` | 0/25 |
| `shuffled_101`, `shuffled_211` | 11/25 and 4/25 |
| `random_101`, `random_211` | 5/25 and 5/25 |

Paired against `full`: fixed 10, broke 2, net +8, interval +0.0000 to +0.8000. Against `answer_only`: fixed 0, broke 1, net −1, interval −0.1667 to 0.0000. Zero-Cool was uniquely right relative to `full` on 11 questions. The map recovered 10 and the letter recovered 11. `paired_correct_donor_wrong` is 0. `full_report_gain_supported` is false. The stored reasons are `Uncertain net gain vs full`, `Uncertain net gain vs native`, `No net gain vs answer_only`, and `No donor-only recovery gain vs answer_only`.

Per report, paired / full / donor / letter / bare: `csit-23111` 3/3/4/4/2, `csit-23333` 10/6/10/10/2, `doppelpaymer` 5/1/5/5/1.

## Validation freeze, 53 questions, 5 reports

Scored when the map was frozen. Not part of the held-out claim.

| Arm | Correct |
|---|---:|
| `full` | 19/53 |
| `bare` | 13/53 |
| `native` | 19/53 |
| `donor` | 38/53 |
| `paired` | 34/53 |
| `answer_only` | 38/53 |
| `mean` | 0/53 |
| `shuffled_101`, `shuffled_211` | 11/53 and 8/53 |
| `random_101`, `random_211` | 15/53 and 13/53 |

Paired against `answer_only`: fixed 0, broke 4, net −4, interval −0.1077 to −0.0256. The interval lies entirely below zero. Decision: `inconclusive`, with the same two reasons as the external panel. The frozen record hash is `905fee04fe2a28cc754847b6f136bad5a7b43909a76a91575a5d1f7e17a3b4c9`.

## What we measured

- On the 44, the mapped state beat Qwen reading the report by 12 questions, with a report-clustered interval from +16.1 to +41.9 percentage points, and it beat both shuffled maps and both random edits.
- The letter control matched Zero-Cool at 36 of 44 and outscored the map by 2. The map recovered 14 of the 16 questions only Zero-Cool got; the letter recovered 16.
- The map was never right when Zero-Cool was wrong, on the 44, on the 25, or on the 53 validation questions.
- Qwen without the report scored 13 of 44. Qwen with the report scored 22. Writing Qwen's own full-report state back into the bare prompt also scored 22, on the same questions. The average training state scored 0.
- The 25-question CrowdStrike panel has the same shape and a weaker interval: the gain against Qwen-with-the-report includes 0, and the letter again matches the donor and beats the map.
- The validation freeze, chosen before the held-out run, already showed a loss against the letter, with the interval below zero.

## What we infer

The part of Zero-Cool's state that moves Qwen's letter is close to the letter Zero-Cool already picked. The map beats a Qwen that has the report, and it beats shuffled and random edits of the same size, so the intervention is doing something orderly. It does not beat a single centroid per letter. The donor still has to run at inference time. This is a donor-conditioned edit of one Qwen residual, not a change to Qwen's weights and not a result about Qwen answering these reports on its own.

## What we don't know

- Whether another layer, token, or map class would carry more than the letter. This run froze one site and one Procrustes map.
- Whether the result holds for a donor and a receiver that share less. These are different architectures, 2304 and 1024, but the test is one task: pick a letter about a report.
- How much of the 44-question gain sits in a few reports. Report `240215` alone is 14 of the 44 questions. The resample treats the report as the group, which is why the intervals are wide, and it does not remove that concentration.
- The 25-question panel has 3 reports. An interval from 0 to +80 points does not pin down a CrowdStrike gain.

## Files

Packed from the Eidos run directories. Question text, option lists, source PDFs, and extracted report text are not in this tree. The Warzone stem and options above are the one quoted item. `writer.lock` files were empty and were left out. Model weights are not included. The spec files record the weight-file hashes.

- `results/cyber_report_transfer/heldout/report.json` and `plan.json`. The 44 score files are `heldout/external/test/*.json` and the 25 are `heldout/crowdstrike/test/*.json`. Each file has both orders, letter scores, edit norms, the gold index, and a prompt hash.
- `heldout/external/{donor,qwen}/*.npz` and `heldout/crowdstrike/{donor,qwen}/*.npz` are the last-token states used at intervention, shape `(2304,)` and `(1024,)`, plus that capture's letter scores. Two files per question, one per option order.
- `results/cyber_report_transfer/fit/maps.npz` is the paired map and the two shuffled maps, with means, scales, ranks, the letter centroids, and `counts`. `fit/frozen.json` is the hash manifest. `fit/report.json` is the validation freeze. `fit/validation/*.json` are its 53 score files. `fit/donor` and `fit/qwen` are the 212 fit-and-validation states per model.
- `results/cyber_report_transfer/localize/` is the Qwen-only site search: `selection.json` on the fit questions, `report.json` on the validation questions, and the per-question score files.
- `results/cyber_report_transfer/models/donor_spec.json` and `qwen_spec.json` are the stack records.
- `results/cyber_report_transfer/cohorts.json` lists question id, report id, and publisher. It was joined from the question index at pack time so the recount can check the publisher split without shipping the questions.

Left in the Eidos run directory, on purpose: the source PDFs and text under `runs/soc-decision-sources` and `runs/soc-source`, the option-token distillation in `soc_transfer` (that run stopped before Qwen results), and the separate 281-question baseline log.

```bash
python experiments/cyber_report_transfer/recount.py
```

NumPy is enough. The script does not load a model.
