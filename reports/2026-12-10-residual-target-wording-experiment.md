# Does the training wording make the fix brittle?

## The question

Every training fix so far came from one rewording of each question. We asked whether a fix trained on the average of several wordings helps Qwen3-1.7B-Base answer country questions it has never seen, more than the fix trained on one wording.

We tested this because the previous step failed on fresh questions. There, we compared several ways of fitting the map on 96 sites we had already seen, and the selection rule picked a rank-8 Procrustes map. On 96 fresh sites it scored 60, while the 1.7B alone scored 62. One wording per training question is a possible reason, and nothing had tested it yet.

## What stayed fixed

- **Qwen3-8B-Base:** Its hidden state after block 11 at the prompt's last token, 4,096 numbers.
- **Qwen3-1.7B-Base:** Its hidden state at the same place, 2,048 numbers.
- **Training questions:** The same 13 `landmark_in_country` facts as before, with their saved 8B hidden states.
- **The question prompt:** `What country is {subject} in? It is in`.
- **The old training fix:** The 1.7B's hidden state on `'{subject} is in the country of'`, minus its hidden state on the question prompt.
- **Three new wordings, chosen before the run:**
  1. `The country containing {subject} is`
  2. `{subject} is located in the country of`
  3. `Which country is home to {subject}? The answer is`

Before fitting, the script replays all 42 original training prompts in their original batches, and it runs every new wording in that same 42-row batch layout. If any original answer differs from the saved run, it records the mismatch and stops. Earlier runs showed that a different batch layout can change answers, and this check guards against that.

## How the new fixes are built

For each of the 13 training questions, a new wording is kept only when the 1.7B answers it with the right country. The new training fix is the average of the old fix and the fix from each kept wording. If fewer than 8 training questions keep at least one new wording, the script stops before fitting or testing.

We fit the same full Procrustes map twice, on the same 8B hidden states and the same set of eligible questions: once to the old one-wording fixes, and once to the new averaged fixes. The wording of the training fix is then the only planned difference between the two maps. The one-wording map is refit on the eligible questions only, so it can use fewer than 13.

Each map is compared with its own single fix (the average of its training fixes, used on every question) and with three maps fit on shuffled pairs (seeds 101, 211 and 307). Every fix is scaled to the size the one-wording map predicts for that prompt, so all of them push about equally hard and the comparison is about direction. The run also records the size each fix actually had after rounding to bf16.

## Data and the rule for success

- **Development:** The 96 sites from the donor-contribution run and the 96 from the estimator run. We report them for description only. The new wordings and the test sites were chosen without looking at these results.
- **Test:** 96 new UNESCO sites, chosen by a fixed rule, sharing no site ID or normalized subject with earlier sets. The planning check counted 59 countries. Countries can repeat across sets.

A **rescue** is a site the 1.7B gets wrong alone and right with the fix, and a **loss** is the reverse. The new map passes only if, on the test sites, its rescues minus losses are above zero, and it beats the one-wording map, its own single fix and each of the three shuffled maps on paired wins minus losses.

The rule is strict on purpose, and the study is exploratory. A pass would support this way of building the fix on these test sites. It wouldn't show that the two models are broadly compatible, or say anything beyond this relation and prompt. A fail still tells us that this averaged fix, fixed in advance, didn't pass on fresh sites.

## How the run went

The script passed a Python syntax check and the CPU-only `--plan-only` check. That check confirmed the 13 saved training questions, the three wordings, 192 development sites, 96 test sites and no shared site IDs.

The first full attempt found 12 eligible training questions, then stopped before fitting because the script was missing its `fit_family` import. That log is kept as `results/lre_residual_map_target_variants_run1_incomplete.jsonl`, and it supports no result.

After fixing the import, the input and cohort checks passed again, and the completed run recorded the hash of the exact script it used. Its output is `results/lre_residual_map_target_variants_run2.jsonl`.

## What we measured on the 96 test sites

- The 1.7B alone got 66 right and 30 wrong.
- The one-wording map rescued 6 and lost 6, so 0.
- The averaged map rescued 9 and lost 2, so +7. Compared site by site with the one-wording map, it won 7 times and lost 0.
- Its single fix also scored +7. The averaged map against its single fix was 2 wins and 2 losses, a tie.
- The three shuffled maps scored +5 (seed 101), +10 (seed 211) and +9 (seed 307). The averaged map lost to seed 211 by 0 wins to 3 losses, and to seed 307 by 0 wins to 2 losses.
- Qwen3-8B got 15 of the 1.7B's 30 misses right. The averaged map rescued 5 of those 15, the same as its single fix, while two of the shuffled maps rescued 7 each.
- 12 of the 13 training questions kept at least one new wording. The three new wordings were answered correctly on 3, 12 and 9 of the questions.

The averaged map beat the one-wording map on these sites, but it failed the rule we set in advance: it tied its single fix and lost to two shuffled maps. So this gain doesn't show that pairing each 8B hidden state with its own question helped. The study is still limited to 12 training questions, one set of 96 test sites and one relation. There's no confidence interval and no repeat.

The strict grader counts a reply only when it starts with the country. Counted by the right country anywhere in the first line, the 1.7B alone and the averaged map both got 79 of 96. See the [Dec 11 recount](2026-12-11-counting-by-meaning.md).

## Data notes

The public LRE endpoint returned a `country_language.json` whose hash differs from the frozen manifest, so the fetcher stopped as designed. For this run, the cached dataset was checked file by file against all 26 expected hashes before it was placed in the checkout as ignored local input. The dataset files aren't committed.

The harness pins every input by SHA-256, and the completed run records its own script hash. The incomplete run1 and the completed run2 stay as separate records.
