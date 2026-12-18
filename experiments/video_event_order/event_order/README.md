# Event order transfer

Run from the Eidos repository on Spark.

```bash
runs/benchmark-venv/bin/python -m event_order runs/event-order-02
```

The benchmark environment uses Python Optimal Transport 0.9.6.post1. To reproduce it elsewhere, install that release into the benchmark environment. The two model snapshots must already be cached. A run directory records its manifest, source hashes, model revisions and dependency versions. Use the same directory to continue an interrupted run and a new directory after a protocol change.

| Stage | What it does | Artifact |
| --- | --- | --- |
| `prepare` | Define 80 fit, 24 validation and 48 test scenes. Show two objects moving in opposite orders with identical frames and endpoints. Present each pair under both answer-option layouts. | `manifest.json`, two preview videos |
| `capture` | Capture Qwen3-VL-8B and InternVL3.5-8B activations at the last question and prompt tokens after blocks 8, 17, 26 and 34, counted from zero. | Fit and validation NumPy archives |
| `readout` | Fit an order readout at each position and report validation accuracy and unmodified model answers. | `readout.json` |
| `native` | Show InternVL each clip and replace one activation with InternVL’s own activation from the other order. Verify what the next block receives and compare with two random directions of the same delivered size. | `native-validation.json` |
| `alignment` | Compare Procrustes, ridge, paired nonlinear maps and unpaired correspondence methods. Compute retrieval and distance agreement. | `alignment-validation.json` |
| `validation` | Score up to six maps against shared answer, wrong scene and random controls. Freeze separate winners for interchange and rescue. | `transfer-validation.json` |
| `test` | Open 48 untouched synthetic scenes after selection. Compare winners, linear references and controls. Report accuracy, changes in both directions and paired intervals resampled by scene. Repeat the native swap at the frozen site. | `result.json` |

Use `--through STAGE` to stop after a stage and reuse its results later. The default runs through test. On interrupted intervention stages, the runner reuses completed scene records.

The answer score selects the higher next-token likelihood of A or B, including single-token forms with a leading space. Each scene is the unit of resampling. The native swap must beat its random controls on validation before the transfer stages open.

The swap test uses the difference between the mapped activations of the two orders, scaled by 0.5. The accuracy rescue test uses only the actual input video and moves the recipient activation halfway toward the mapped donor activation. It works without a reversed clip at inference. The controls account for edit size and whether the donor already prefers the answer. A randomized wrong scene with the same donor answer is preferred where available.

The geometry arm learns three small decoders per model to predict the onset times of the two objects. It measures straight-segment lengths under their average pullback metric. It compares this task-specific metric with Euclidean distance, and tests local distance distributions, fused Gromov–Wasserstein and an optional refinement using mutual nearest neighbors. True correspondences are hidden from the unpaired solver. Both decoders are supervised on timing labels from their respective fit sets. This is an adaptation of *Identifiable alignment of unpaired representations* to event order. All test claims are limited to this controlled synthetic distribution.

- [Identifiable alignment of unpaired representations](https://arxiv.org/html/2611.11460v1)
- [Plato’s Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
