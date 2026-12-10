> **Historical result.** This report records the initial 64-site result. Later replication and UNESCO results are in the [December 10 audit](2026-12-10-map-fit-audit.md). The initial result did not repeat as a paired-map advantage over the mean control on the 96-site UNESCO cohort.

# Qwen donor residual map experiment

Recorded December 8, 2026 on DGX Spark.

## Result

An edit predicted from Qwen3-8B-Base improved Qwen3-1.7B-Base from **31 of 64 to 39 of 64** correct on previously unused landmark-to-country questions. It rescued **10** answers and lost **2** under the frozen grader. The three best controls each gained **4** answers. The paired edit gained **8**, passing the runner’s criterion of positive net gain over clean 1.7B and every control.

The comparison addresses a specific question. Does the activation from 8B help predict a useful change for each individual 1.7B input? The paired fit used thirteen training pairs from the same relation. The held-out result supports that prediction on this cohort. Generalization to a second cohort, other relations, and live routing remains open.

## How the experiment changed

| Step | What we tried | What we measured and changed |
|---|---|---|
| 1. Establish a native intervention | Inspect embeddings, hidden states, and next-token scores in Qwen3. Patch a last-token activation during inference. | A logit readout showed when Paris became easy to decode. Zeroing reduced its probability, but that disturbed a large activation. Later native swaps changed the capital to the intended donor answer across four eligible pairs, with matched random edits as controls. |
| 2. Align the two model widths | Capture 4,096 coordinates from 8B and 2,048 from 1.7B. Fit a centered rotation and scale, initially with 64 principal components. | Paired examples aligned better than shuffled ones. A mapped France vector moved Paris from rank 82 to rank 5 in the Germany example. Paris remained below the top token. A compressed native vector also lost useful behavior. |
| 3. Separate compression from transfer | Fit wider maps, compare last-prompt-token and subject-token sites, and compare native, projected native, and mapped swaps. | Native and mapped swaps behaved differently even on the same prompt. Wider fits increased measured rank but did not repair the capital benchmark. In one comparison native swaps flipped 20/28 while projected native and mapped swaps flipped 0/28. |
| 4. Check data and grading | Start with PopQA and a capital benchmark, then use the public Linear Relational Embedding (LRE) Relations dataset. Audit the prompt templates and response grader. | Some PopQA validation splits had no usable swaps. An early search selected a block pair when all validation counts tied at zero. The later procedure checked usable validation coverage and preserved raw continuations so grading changes could be audited. |
| 5. Test factual interchange | Use subject-disjoint LRE splits, fit on facts both models recall, and validate the block pair by answer flips. | We carried forward block 11 in both models and the 155-fact reference fit. One held-out interchangeable-subject comparison produced 16/37 mapped flips, 24/37 native flips, and 4–11/37 for the individual shuffles. A 246-row fit gave 15/37, so adding rows was insufficient by itself. |
| 6. Measure same-fact rescue and regressions | Patch a question with its own mapped 8B activation. Count new correct answers and previously correct answers lost. Test weaker strengths and a fixed average edit. | One mapped full-strength run rescued 11/93 misses and broke 32/96 correct answers. Strength 0.25 later rescued 1/62 and broke 3/69. The fixed-vector EasySteer candidate rescued 1 and lost 1, below the strongest control. We dropped the fixed-edit search. |
| 7. Simplify delivery | Separate the steering runtime from the scientific question. | EasySteer first encountered a missing Ninja executable. A later run found target-row errors within tolerance but compared surrounding rows from different forward passes. Its observer retry failed on function serialization. We returned to PyTorch hooks and checked delivery in the same forward pass. |
| 8. Score the entire cohort | Apply the frozen subject-token map to all 354 unused questions. Use donor correctness and the three recovery probes to interpret subsets. | Clean 1.7B scored 96/354. Full replacement scored 75/354 with 8 rescues and 29 losses. Quarter strength scored 94/354 with no rescues. Among 28 dark memories, full replacement rescued 2 and individual controls rescued 2–4. |
| 9. Isolate the patch location | Use 1.7B activations from successful paraphrases on 14 confirmed misses. Compare the subject token, final token, both, and a wider end-aligned overlap. | Native rescues were 1, 5, 7, and 7 of 14. The two-token and wide edits shared five rescues. The wider edit’s random controls rescued zero. This identified a useful recipient intervention site on this diagnostic. |
| 10. Test 8B at those sites | Fit a separate final-token map and test subject-only, final-only, and both on 120 unused subjects. | Clean scored 31/120. The mapped arms scored 26, 31, and 25. The final-token edit had only one loss but no rescues among the 14 donor-correct misses. None of the new layouts beat its controls. |
| 11. Fit toward a successful recipient state | Map 8B’s original-prompt activation to 1.7B’s final-token activation from a successful paraphrase. Compare original versus paraphrased targets on the same fit pairs at the same edit size. | Only 33 of 155 candidates qualified. The new map fixed 5 and lost 12 on 120 questions, versus 2 fixed and 21 lost for the same-size original target. A shuffle reproduced the new map’s right and wrong answers exactly. Three of the five holdout relations were absent from fitting. |
| 12. Learn the change within one relation | Restrict fitting and evaluation to landmark-to-country. Predict the difference between the two recipient activations and add that difference to the live recipient state. | The paired edit achieved a positive net gain and beat the average, shuffled, and random controls. Thirteen of 42 fitting candidates qualified. |

The local investigation log holds further PopQA, capital, rank, and runtime details. Hazy Research’s published method uses subject-token swaps, a centered Procrustes fit with a global scale, and separate checks for whether a missed answer is recoverable. The final residual experiment is our own extension using the public LRE Relations prompts and local grader. [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [LRE factual relations](https://lre.baulab.info/data/factual/)

## Final procedure, step by step

1. **Freeze the models and site.** Use Qwen3-8B-Base as the donor and Qwen3-1.7B-Base as the recipient. Capture the final prompt token after the eleventh decoder block in both. The PyTorch hook uses zero-based index 10 and verifies the input to the following block.
2. **Choose fitting candidates from already examined inputs.** Read clean results from the previous recall-target, donor-position, and full-replacement reports. Keep landmark-to-country cases where 8B was correct and 1.7B missed. Deduplicate by normalized subject. This produced 42 candidates. Separately select 64 unused subjects from the same published relation, excluding subjects from the earlier experiment manifests and fitting inputs. Holdout selection uses subject identity and the frozen ordering, independent of current model answers.
3. **Verify each training trio in the current runtime.** Generate an answer from the 8B original prompt, the 1.7B original prompt, and 1.7B with each eligible published alternative wording. Use the first paraphrase that succeeds when 8B gets the original right and 1.7B misses it. For example, the direct prompt for Peremyshliany ends in `It is in`. The alternate ends in `is in the country of`. The accepted country is Ukraine. Thirteen trios passed.
4. **Capture the target change.** Let `x` be the 4,096-value final-token vector from 8B on the original wording. Let `y` and `y_good` be the two 2,048-value vectors from 1.7B on the failed original and successful paraphrase. Compute each training target as `d = y_good - y`.
5. **Fit the map.** Stack the thirteen `x` and `d` vectors as rows. Center each table by its training mean. Factor the cross-product `XᵀD = UΣVᵀ` with thin singular value decomposition, then use `R = UVᵀ`. Compute `s = ‖D‖F / ‖X‖F`, where the Frobenius norm is the square root of the sum of all squared entries. The predicted edit is `d̂ = mean(d) + s (x - mean(x)) R`. The paired fit had numerical rank **12** at the implementation’s tolerance, consistent with centering thirteen rows. Directions beyond the supported training span remain underdetermined by those examples.
6. **Score the clean holdout for both models.** Use greedy generation, batches of up to 16, and up to 24 generated tokens. The benchmark grader scores the leading answer against recorded labels and supported wrappers. Save raw completions for audit. Clean 1.7B got 31 right, clean 8B got 27 right, and 8B got 8 of 1.7B’s 33 misses right.
7. **Apply the predicted edit.** For each original holdout prompt, combine the prediction with its clean recipient activation as `y_edit = y_live + d̂`. Give PyTorch the resulting vector to write at the final prompt position during the initial prompt pass. The hook checks that the next decoder block receives the requested value in model precision. The remaining prompt positions and model parameters are outside the write. Score every holdout question to count both rescues and regressions.
8. **Run the controls on the same prompt batches.** The mean arm uses the direction of the average training change. The two shuffled fits retain the source vectors and target distribution and permute the target rows with seeds 101 and 211. The random arm uses Gaussian noise with seed 101. For each prompt, rescale each control edit to the paired edit’s Euclidean norm before casting to model precision. The mean control has a fixed direction and takes its per-question magnitude from the paired edit.
9. **Apply the decision criterion.** A rescue is a clean 1.7B miss that becomes correct. A loss is a clean correct answer that becomes a miss. Net gain equals rescues minus losses. The paired edit qualifies when net gain exceeds zero and exceeds the best control on the same 64 prompts.

The thirteen verified training subjects were Peremyshliany, Mahalangur Himal, Bannu, Queen Charlotte Mountains, Orikhiv, Dornbirn, FC Gorodeya, Allersberg, Pakpattan, Dwarka, Lismore GAA, Lower Assam, and Gmina Leszno. Their accepted country labels span ten distinct countries.

## Completed holdout results

| Arm | Correct / 64 | Rescued / 33 misses | Lost / 31 correct | Net change | Rescued / 8 donor-correct misses |
|---|---:|---:|---:|---:|---:|
| Clean 1.7B | 31 | 0 | 0 | 0 | 0 |
| Paired 8B prediction | **39** | **10** | **2** | **+8** | **3** |
| Mean training change, size matched | 35 | 7 | 3 | +4 | 2 |
| Shuffled fit 101 | 35 | 8 | 4 | +4 | 1 |
| Shuffled fit 211 | 35 | 8 | 4 | +4 | 2 |
| Random 101 | 28 | 3 | 6 | −3 | 2 |

The paired edit improved accuracy from **48.4% to 60.9%**, an increase of **12.5 percentage points**. It scored four more correct answers than the best controls. Against the mean direction it recovered three additional misses and preserved one additional correct answer. The paired and mean arms agreed on the other 60 questions. Compared with shuffled seed 211, the paired arm won on five questions and lost on one.

| Paired rescue | Accepted country | Clean 8B correct | Controls that also answered correctly |
|---|---|:---:|---|
| Parippally | India | No | Mean, shuffle 101, shuffle 211 |
| Federally Administered Tribal Areas | Pakistan | Yes | Mean, shuffle 211, random 101 |
| Kitakami Station | Japan | No | Mean, shuffle 101, shuffle 211 |
| bpost | Belgium | Yes | Random 101 |
| Kume District | Japan | No | Shuffle 101 |
| Vaujany | France | No | Mean, shuffle 101, shuffle 211, random 101 |
| Medaram | India | No | Shuffle 101 |
| Dumka district | India | No | Mean, shuffle 101, shuffle 211 |
| Junnar | India | No | Mean, shuffle 101, shuffle 211 |
| Louth County Council | Ireland | Yes | Mean, shuffle 101, shuffle 211 |

The two measured losses were **Kahrizak** and **Montiel**. Kahrizak’s accepted answer was Iran. The edited completion opened with Kahrizak and mentioned Iran later, so the leading-answer grader rejected it. Montiel’s accepted answer was Spain and the edit produced Montenegro. Both remain losses in the frozen scoring. Kahrizak is a concrete case for a separate grading audit.

## What the result supports

- **Question-specific direction helped in this run.** The mean control shares the paired edit’s magnitude for each input. At that magnitude, the paired direction produced four more correct answers. Median delivered norms across arms were between 116.1857 and 116.1983.
- **The gain is in the pattern of fixes and losses.** Each paired rescue was also recovered by at least one control. The positive result comes from the paired edit recovering more answers and preserving more correct answers across all 64 prompts.
- **The mechanism can help even when clean 8B generation fails.** Seven of ten paired rescues occurred on questions clean 8B also missed. The experiment measures the effect of using 8B’s activation. Whether those seven edits unlocked facts already represented by 1.7B, depended on wording, or used another mechanism remains unknown.
- **The protocol corrections changed together.** The successful run combines one-relation fitting, successful paraphrase targets, and addition to the live activation. The controls test whether the trained direction matters in this setup. They leave the individual contributions of relation matching and residual prediction unresolved.
- **Scope is one relation and one held-out cohort.** The fitting candidates were deliberately selected from previously examined misses. The 64 holdout questions were unused subjects from the same pinned dataset. The evidence supports a repeat on another frozen set, including a separate check of answer grading, before a broader accuracy or deployment claim.

## Runtime and measured costs

The runner slices out the final-token vector on the GPU before copying it to the CPU. It saves donor training and holdout captures with a fingerprint derived from the inputs, model revision, block, generation budget, and relevant sources. This run created the cache. Reusing it can skip the donor load and capture for repeated analyses of these inputs. A cache-hit speedup has yet to be timed.

| Measured stage | Seconds |
|---|---:|
| Load 8B | 110.84 |
| Capture and score 8B training and holdout | 13.96 |
| Load 1.7B | 19.13 |
| Verify fitting trios in 1.7B | 3.18 |
| Fit all three maps | 3.14 |
| Score clean 1.7B holdout | 2.29 |
| Score the five edit arms | 9.89 |

These are logged stage times from one run. Moving or loading model weights dominated the recorded stages. Reducing the capture to one row and reusing donor captures address repeated data movement without changing the experiment’s alignment math.

## Reproduction and provenance

Run from the existing project environment with the prior manifests, model snapshots, and LRE files available. The runner creates a new report exclusively. For an intentional repeat, pass a fresh `--output` path.

```bash
cd /home/harsh4786/diffing-toolkit/.venv
./bin/python test_lre_residual_map.py --output lre_residual_map_repeat.jsonl
```

| Item | Version or identifier |
|---|---|
| Qwen3-8B-Base | `49e3418fbbbca6ecbdf9608b4d22e5a407081db4` |
| Qwen3-1.7B-Base | `ea980cb0a6c2ae4b936e82123acc929f1cec04c1` |
| LRE Relations checkout | `1b9ec3cf2b8368e42bde7e80fcef384312a6ec07` |
| Python / PyTorch / Transformers | `3.12.13` / `2.11.0+cu130` / `5.12.1` |
| Inference precision and attention | Bfloat16, PyTorch eager attention |
| Donor cache | `.venv/platos_key_capped_fit_captures/residual_map_donor_9f7792511a93e2c4.safetensors` |
| Donor cache SHA-256 | `1e45ac3c68a3222e8924cd9509fd6a5a00360512d7377421c43fb4a06770224a` |
| Final runner SHA-256 | `334b8731eda1a75f639e06c0d6f2beb9e68d7c58d2d64feff13731f919b03b32` |

Per-run manifests and reports remain in the Spark workspace under `diffing-toolkit/.venv`. The completed report contains the exact prompts, candidate and selected fitting rows, controls, all completions, timings, and per-question outcomes. The top-level `block=11` in the manifest specifies the applied site. The `after_block` values nested in the model specs are inherited from older experiments.

| Local report file under `.venv` | SHA-256 |
|---|---|
| `lre_full_replacement_pytorch.jsonl` | `b19cae4cc7f98d231088af2285789fbcb07a99d5dd6a1ffa535c8075d8cb7513` |
| `lre_native_paraphrase.jsonl` | `a1ac365230ac7b56d549395161cb37220eb5bed7fc3ce6a384d79200eda07da1` |
| `lre_patch_positions.jsonl` | `e784672d0eb3aa3f6d0d5dba1c3d7833fe3d5e3d1625dfb165f9fb0c640815a8` |
| `lre_donor_positions.jsonl` | `16baad7bda0e2e7a9f33622373569933f1c9db0f7adb843f4d569780dd2afd31` |
| `lre_recall_target_map.jsonl` | `6f2d37981a9be39162d0dee0c67c2f6834c2ac30c2edc536f32bf02ecd5cae74` |
| `lre_residual_map.jsonl` | `54b5b848dd95adfe21ef64ea79fa59d781bc2f10c4d93d43e96599d5668334e8` |

The final runner is `.venv/test_lre_residual_map.py`. The hook is in `.venv/find_donor_patch.py`, and the fitting implementation is in `.venv/test_platos_key_lre_capped_fit.py`. These are local experiment sources. The Git report records their role and the final runner digest.
