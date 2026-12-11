# Residual target wording experiment

## Question

Does fitting the 8B-to-1.7B map to a residual averaged across several answerable prompt wordings improve held-out country recall over fitting to one rewrite wording?

This isolates a target-construction choice after the latest map-estimator comparison failed its held-out gate. In that comparison, rank-8 truncated Procrustes was selected using a previously seen 96-site development cohort, then scored 60/96 on the fresh test while clean 1.7B scored 62/96. The single-rewrite target was built from one alternate prompt wording for each of 13 fit facts. Wording dependence is therefore an open hypothesis, not an established cause of the miss.

## Frozen setup

- Donor: Qwen3-8B-Base, block 11 output at the final prompt token, 4,096 values.
- Recipient: Qwen3-1.7B-Base, block 11 output at the final prompt token, 2,048 values.
- Fit facts: the same 13 previously selected `landmark_in_country` facts and their frozen donor vectors.
- Baseline recipient activation: the original prompt `What country is {subject} in? It is in`.
- Existing single-rewrite target: recipient activation after `'{subject} is in the country of'` minus the baseline activation.
- New prompt wordings, fixed before the run:
  1. `The country containing {subject} is`
  2. `{subject} is located in the country of`
  3. `Which country is home to {subject}? The answer is`

All 42 original fit prompts are replayed in their original batches before fitting, and every new wording is also evaluated with that 42-row batch layout. The script records replay mismatches and stops if any original direct or rewrite answer differs from the frozen run. This protects the fit from the batch-shape drift seen in earlier iterations.

## Target construction and comparison

For each of the 13 fit facts, keep a new wording only when the recipient's generated answer matches the fact's accepted country answer. The multi-wording residual target is the arithmetic mean of the old rewrite residual and each correct new-wording residual for that fact. Require at least 8 fit facts with one or more correct new wordings; otherwise stop without fitting or testing.

Fit the same full Procrustes estimator twice, using the same donor rows and the same common set of eligible facts: once with the single-rewrite residual targets, and once with the multi-wording residual targets. This makes the target definition the planned difference between maps. The single-rewrite comparison map is refit on the common eligible subset, so its fit-row count may be less than 13.

Compare both maps with the corresponding shared-mean residual and three shuffled-pair maps (seeds 101, 211, 307). Rescale all evaluation edits to the single-rewrite map's per-prompt predicted norm. The amplitude is therefore held approximately constant; the experiment compares the mapped direction and its consequences, not larger versus smaller edits. The report also records post-bfloat16 delivered norms.

## Data splits and decision rule

- Development: the 96 UNESCO sites from the donor-contribution run and the 96 from the completed estimator run. They are used for descriptive reporting only; the three templates and final test cohort are not selected using their outcomes.
- Final test: 96 deterministically selected UNESCO sites, disjoint from the previous cohorts by UNESCO site ID and normalized subject. Planning check found 59 represented countries. Country-level disjointness is not required, so countries can recur across splits.
- Success requires the multi-wording map to have positive net rescues minus losses over clean 1.7B, and to beat the single-rewrite map, its own mean, and each of its three shuffled maps in paired wins-minus-losses on the fresh test.

The decision is deliberately strict and exploratory. A pass would support this target construction on this held-out cohort; it would not establish broad model compatibility or generalize beyond this relation and prompt family. A fail is still informative: it means this predeclared multi-wording target did not pass the held-out criterion under the frozen setup.

## Status and provenance

The harness passed Python syntax compilation and the CPU-only `--plan-only` check. The check verified the frozen 13 fit facts, three fixed templates, a 192-site development set, a fresh 96-site test set, and zero site-ID overlap. The first end-to-end attempt found 12 eligible fit facts, then stopped before fitting because the script omitted its `fit_family` import. That incomplete log is preserved at `results/lre_residual_map_target_variants_run1_incomplete.jsonl` and supports no outcome claim.

The import was fixed, the frozen-input and cohort checks passed again, and the completed run used the exact corrected script version recorded by its hash. Its raw output is preserved at `results/lre_residual_map_target_variants_run2.jsonl`.

### Measured outcome

- Final test clean recipient: 66/96 correct; 30 misses and 66 already-correct answers.
- Single-rewrite map: 6 rescues, 6 losses, net 0.
- Multi-wording map: 9 rescues, 2 losses, net +7 over clean. Against the single-rewrite map it had 7 paired wins and 0 losses.
- Multi-wording shared-mean control: also net +7; multi map versus its mean was 2 wins and 2 losses, a tie.
- Multi-wording shuffled controls: seed 101 net +5, seed 211 net +10, seed 307 net +9. The multi map lost to seeds 211 and 307 in paired comparisons (0 wins vs 3 losses, and 0 wins vs 2 losses).
- The donor was correct on 15 of the recipient's clean misses; the multi map rescued 5 of these, matching its mean control and trailing two shuffled controls, which each rescued 7.
- Twelve of the thirteen fit facts were eligible. The three new templates were answered correctly on 3, 12, and 9 selected facts respectively.

The multi-wording target improved over the single-rewrite map on this one fresh cohort, but it did **not** pass the predeclared donor-specific success rule: it tied the mean and lost to two shuffled maps. The observed gain therefore does not show that the learned donor-to-recipient pairings contributed useful information. The study remains limited to 12 fit rows, one 96-site test cohort, and one relation/prompt family; no confidence interval or independent replication was run.

The public LRE data endpoint returned a `country_language.json` file whose hash differs from the frozen manifest, so its fetcher stopped as designed. For this check, the already-cached local dataset was validated file by file against all 26 expected hashes before staging ignored local inputs in the repository checkout. The dataset files are excluded from the commit.

Inputs are pinned by SHA-256 in the harness, and the completed report records its own script hash. Keep the incomplete run1 and completed run2 files as separate records.
