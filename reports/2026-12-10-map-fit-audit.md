# Critical audit of the Qwen3 donor-to-recipient map

**Date:** 2026-12-10

**Status:** Historical results audited; estimator comparison completed once; donor-specific gain not demonstrated.

**Primary question:** Does an 8B-conditioned map improve 1.7B answer correctness beyond controls?

## Executive finding

An earlier 96-site run raised Qwen3-1.7B-Base from 60/96 correct to 68/96 with the paired map; a donor-sized mean edit also scored 68/96. The estimator follow-up selected rank-8 Procrustes on the previously seen development cohort, but the frozen estimator scored 60/96 on a new 96-site cohort versus 62/96 clean and 60/96 for the legacy map. The follow-up does not show a useful accuracy gain or an advantage over the legacy donor map.

The most concrete fitting weakness remains that thirteen training pairs constrain at most twelve centered directions, while the legacy implementation constructs a 4,096-by-2,048 Procrustes map from all 2,048 singular-vector pairs. The completed follow-up compared that map with truncated and regularized estimators. Rank restriction did not improve held-out correctness over the legacy map on this cohort.

## Basic facts and requirements

| Claim | Status | Evidence |
|---|---|---|
| Clean 1.7B answered 60/96 UNESCO prompts correctly. | Measured | `results/lre_donor_contribution.jsonl` |
| Clean 8B answered 75/96 correctly. | Measured | Same report’s donor results |
| The paired edit rescued 9 clean misses and broke 1 clean correct answer. | Measured | Same report |
| The donor-sized mean edit also rescued 9 and broke 1. | Measured | Same report |
| Paired map versus donor-sized mean had 2 wins and 2 losses. | Measured | Same report’s per-arm answers and comparison counts |
| The current fit had 13 rows and effective rank 12. | Measured | Fit records in the three reports |
| The current map’s unconstrained directions caused its weak performance. | Unknown | Plausible from rank and map construction; the earlier reports did not compare estimators on a fresh cohort |
| The positive mean direction mostly reflects prompt wording. | Hypothesis | The same single rewrite was used for all 13 target pairs; no wording-control target was measured |

The surviving requirement, owned by the project user, is to improve answer correctness using an 8B-derived map. A donor-specific claim additionally requires beating a same-size mean edit and shuffled pairing. The model pair, block 11, final prompt token, original 13 fit pairs, and recipient residual target remain fixed in the next experiment so the estimator is the factor under study.

## What the earlier procedure established

1. The 8B donor and 1.7B recipient use pinned model revisions and the same landmark-to-country relation.
2. The fit selected 13 facts where 8B recalled the original prompt, 1.7B missed it, and 1.7B recalled the published alternate wording.
3. At the final prompt token after block 11, the 8B vector `x` was paired with the 1.7B change `d = y_alternate - y_original`.
4. The map predicted a residual edit and added it to the live 1.7B activation. It did not replace the model weights.
5. The first 64-site result gained 8 net answers and beat its controls by 4. Its 23-site replication scored 2 net gains for the paired map versus 3 for the mean and best shuffle. The later 96-site UNESCO run showed +8 net for the paired edit and +8 for the donor-sized mean. Results across cohorts are mixed.

## Where the technique is weak

### 1. The apparent improvement is not yet attributable to the donor-conditioned map

On the 96-site run, clean 1.7B scored 60/96. The fixed mean edit scored 67/96, and both the donor-sized mean and paired edit scored 68/96. The paired map beat the donor-sized mean on two questions and lost on two. That is zero net advantage with only four disagreements.

This is the most direct answer to whether the current map fit is working: the intervention helped, while this run did not show an added benefit from pairing each donor vector with its own training target. The first cohort’s advantage did not repeat on the 23-site replication or the larger UNESCO cohort.

### 2. The map uses directions the training rows do not determine

After subtracting the training means, thirteen rows have at most twelve independent directions. In the current code, `fit_family` forms `X.T @ D`, where `X` is 13-by-4,096 and `D` is 13-by-2,048. Its rank cannot exceed 12. The code then uses `U @ Vh` from the reduced singular value decomposition across all 2,048 returned singular-vector pairs.

Only the nonzero singular subspaces are constrained by the fit. The remaining near-zero subspaces have no training evidence to determine their orientation, yet the dense Procrustes map can act on them for new donor vectors. PyTorch documents the reduced singular value decomposition dimensions and orthogonality; it does not give those null directions semantic meaning. This is a structural risk, not proof that it caused the measured score.

### 3. The target is one prompt rewrite’s activation difference

All 13 successful target pairs use the exact same wording change:

```text
What country is {subject} in? It is in
                    →
{subject} is in the country of
```

So `d` includes a change in wording and final-token context as well as whatever hidden-state change accompanies successful recall. The current experiment did not measure a wording-only control. This limits what the residual can be called and may help explain why a mean edit performs well. It is a hypothesis, not a demonstrated cause.

### 4. There are few fitting facts for a wide map

The centered fit has rank 12, with a 4,096-coordinate input and 2,048-coordinate output. More importantly, adding more rows alone previously did not reliably improve the swap result. The next test must constrain or regularize the estimator and use a fresh test cohort; it should not claim that rank or sample count alone explains the outcome.

### 5. The evidence is exploratory, not a stable accuracy estimate

The fitting facts were selected from previously examined 1.7B misses that the model could answer under an alternate prompt. Test subjects are held out by subject, but the fit-selection process focuses on recoverable misses. The three UNESCO runs are small and share the country-recall task. They are useful for controlled iteration, not a broad capability claim. Report wins and losses by prompt, not only net counts.

### 6. The experiment differs from Hazy Research’s main transfer setup

Hazy Research aligns native subject-token factual keys from the two models and tests cross-subject swaps. This project instead maps an 8B final-prompt-token vector to a 1.7B activation **change** derived from a successful rewrite, then adds the result to a same-question 1.7B activation. Those are different target variables and interventions. The Hazy results motivate the comparison, but their transfer percentages cannot be used as a benchmark for these runs. See [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key).

## Estimator comparison: protocol and completed result

### Hypothesis

The current full Procrustes completion is unstable because the training data constrain only a small subspace. A map restricted to supported directions or regularized toward small weights may retain the useful donor-conditioned signal and improve held-out 1.7B answers over both the legacy map and a same-size mean edit.

### Fixed inputs

- Donor: Qwen3-8B-Base, revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`.
- Recipient: Qwen3-1.7B-Base, revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`.
- Relation: `landmark_in_country`, LRE data revision `1b9ec3cf2b8368e42bde7e80fcef384312a6ec07`.
- Fit: the same 13 facts and the same alternate-prompt residual targets.
- Intervention: final prompt token after block 11; add the predicted residual to the live recipient activation.
- Development: the previously exposed 96-site UNESCO cohort. It is now explicitly development data, not a fresh test.
- Test: 96 UNESCO sites selected with a new deterministic hash seed. CPU preparation verified 96 distinct IDs, zero overlap with the development IDs, and 61 countries. Subjects used in LRE are excluded; countries may overlap.

### Candidate estimators

1. **Legacy full Procrustes:** the current implementation, retained as the reference.
2. **Truncated Procrustes:** retain only `r = 1, 2, 4, 8, 12` singular directions of `X.T @ D`; this removes the unconstrained completion directions.
3. **Ridge regression:** fit `W = X.T (X X.T + λI)⁻¹ D` on centered rows, with `λ` set from a frozen relative grid. This directly minimizes regularized squared error for predicting the recipient residual. It is a candidate estimator, not an assumption that it will win.

All candidate edits are rescaled per question to the legacy map’s predicted edit norm. This deliberately isolates direction quality; it does not test whether an estimator predicts a better edit magnitude.

### Selection and test rule

- Run all candidate estimators on the development cohort.
- Select using candidate-versus-same-dose-mean net wins first, net change versus clean second, and fewer fitted directions as the tie-breaker.
- Freeze that estimator before reading test outcomes.
- On the fresh test cohort compare the selected estimator with clean 1.7B, the legacy full map, its same-dose mean direction, and a norm-matched shuffled-pair map.
- Report correct/total, rescues, losses, paired wins/losses, donor correctness, and delivered norms for every arm.
- Call the map improved only if the frozen candidate has positive net gain over clean and positive paired advantage over the legacy map, mean, and shuffle on the untouched test cohort. Otherwise report no demonstrated improvement.

The test remains one 96-site cohort, so even a positive result needs another independent replication before a broad claim.

### Why this experiment was selected

It changes the estimator while holding the unusual target definition and fit examples fixed. That makes it a clean diagnostic of the dense, underdetermined Procrustes fit. The fixed-template target remains an explicit limitation and should be the next target-construction study if estimator changes do not produce a controlled gain.

### Measured outcome

The corrected run first replayed all 42 frozen fit and alternate-prompt cases; both direct and alternate answer lists matched the frozen answers. It selected `truncated_procrustes_r8` on the previously seen development set.

| Held-out arm | Correct / 96 | Rescued | Lost | Net vs clean |
|---|---:|---:|---:|---:|
| Clean 1.7B | 62 | — | — | — |
| Same-dose shared mean | 59 | 6 | 9 | −3 |
| Legacy full Procrustes | 60 | 5 | 7 | −2 |
| Selected rank-8 Procrustes | 60 | 5 | 7 | −2 |
| Shuffled-pair map, seed 101 | 58 | 6 | 10 | −4 |

The selected map beat the shared mean by one net answer (2 wins, 1 loss) and the shuffle by two (4 wins, 2 losses). It tied the legacy map in total accuracy, with 2 wins and 2 losses in their direct comparison. It ended two answers below clean 1.7B. Thus the predeclared `selected_beats_all_controls` condition was false: the map neither improved clean accuracy nor beat the legacy map.

On development, clean 1.7B scored 60/96; rank-8 scored 70/96 and beat its same-dose mean by 2 net answers. That development advantage did not carry to test. This measured gap is consistent with selection overfitting, but one test cohort cannot establish why it happened. Rank 12 was measured for the 13-row centered fit; restricting the estimator to rank 8 did not produce an answer-accuracy gain over the legacy map on this test.

The first attempt stopped at replay: direct prompts matched but one alternate-prompt answer did not. Its harness replayed only the 13 selected rows, while the frozen baseline recorded the full 42-row cohort. The initial report saved only mismatch indices, not the changed output, so batch-shape effects are a likely explanation rather than a proven one. The harness was corrected to replay the original full cohorts and log expected and actual mismatches. The completed run passed that replay gate. Both raw records are retained as `results/lre_residual_map_estimators_run1_incomplete.jsonl` and `results/lre_residual_map_estimators_run2.jsonl`.

### Updated next step

Do not keep searching ranks on this test set. The fixed 13 targets all come from one successful wording rewrite, and the paired estimator did not beat the legacy map. Next isolate target construction: keep the facts, model pair, block, evaluation cohort, and scoring fixed, but collect recipient residual targets from several independently successful paraphrase templates. Compare template-specific and averaged targets against the existing target, using development only to choose and a new untouched cohort for the final decision. This tests whether the fit learned a reusable donor-to-recipient relationship or mainly the one rewrite’s wording/context shift. A new test cohort will be needed; the current 96-site test is now used and must not be retuned on.

## Musk-algorithm review

1. **Question requirements:** the useful product outcome is correct recipient answers; “the donor map must win” is a separate scientific attribution criterion.
2. **Delete:** do not add more model families, blocks, prompt relations, or runtime frameworks to this comparison.
3. **Simplify:** compare three estimator families at one frozen block and fit set, with identical per-question dose.
4. **Accelerate:** reuse cached donor fit vectors and prior site outputs; load models only for the development and fresh test captures.
5. **Automate:** keep deterministic cohort construction, hashing, fit-selection records, and per-prompt reporting in the harness. Do not automate retries or tune on the fresh test.

## Sources and limits

- Hazy Research, [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), primary description of native-key Procrustes transfer and controls.
- PyTorch, [`torch.linalg.svd`](https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd), authoritative API dimensions for the reduced singular value decomposition.
- Baulab, [Linear Relational Embeddings](https://lre.baulab.info/), public relation benchmark source.
- UNESCO, [World Heritage dataset](https://data.unesco.org/explore/dataset/whc001/), source for the frozen site snapshot.

The rank explanation above is mathematical interpretation of the saved fit shapes and code. The held-out result is measured; the reason it failed to beat the legacy map remains unknown.
