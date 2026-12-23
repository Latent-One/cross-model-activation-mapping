# Cross-model activation mapping

This repo holds three small studies built on [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) from Hazy Research. Plato's Key rotates and scales one model's hidden state for a subject into another model's space and swaps it in. Across their 20 model pairs, the receiving model then answered with the first model's fact in a median of 41% of cases.

- **[Text models](#text-models-qwen3-8b-base-and-qwen3-17b-base) (Dec 8 to 11):** can Qwen3-8B-Base's hidden state predict a fix that makes Qwen3-1.7B-Base answer its own country questions correctly, and does that fix beat a single fix used on every question? So far, a single fix did about as well each time, and we haven't seen the 8B's state add anything we could measure.
- **[Video models](#video-models-qwen3-vl-8b-and-internvl35-8b) (Dec 17 and 18):** do Qwen3-VL-8B and InternVL3.5-8B keep the same record of which object moved first in a clip, and can Qwen's state fix InternVL's answers? Their states line up on the order, and moving Qwen's state into InternVL fixed 14 of the 20 clips only Qwen got right. A nudge that carried only Qwen's answer letter fixed 18, so what crossed over was mostly the letter.
- **[Cyber reports](#cyber-reports-zero-cool-mini-and-qwen3-06b) (Dec 21):** can a frozen map from Zero-Cool-Mini's hidden state make Qwen3-0.6B answer held-out threat-report questions? On 44 questions the map scored 34 and Qwen reading the report scored 22. A control that carries only Zero-Cool's letter scored 36, so the harness decision is inconclusive.

## Text models: Qwen3-8B-Base and Qwen3-1.7B-Base

We tried a different use of the same idea. We asked whether Qwen3-8B-Base's hidden state can predict a fix that makes Qwen3-1.7B-Base answer its own country questions correctly, and whether that fix does better than a single fix used on every question.

So far, the fixes raised the score on some sets of questions and lowered it on others, and a single fix used on every question did about as well each time. We haven't seen the 8B's state add anything we could measure.

### How the fix works

Every question uses the same prompt, `What country is {site} in? It is in`. We read each model's hidden state at the prompt's last token, after block 11. That's 4,096 numbers for the 8B and 2,048 for the 1.7B.

To train, we picked 13 questions the 8B answered correctly and the 1.7B missed, but got right again when reworded as `{site} is in the country of`. For each one, the training fix is the change in the 1.7B's hidden state between the two wordings. We then fit a rotate-and-scale map (a Procrustes map) from the 8B's hidden state to that change.

On a new question, the map turns the 8B's hidden state into a predicted fix, and we add that fix to the 1.7B's own hidden state while it answers. The 1.7B's weights stay unchanged. Both models run in bf16 with greedy decoding.

A gain only counts for the 8B if it beats fixes of the same size that can't carry what the 8B knows about each question:

- **Single fix:** The average of the 13 training fixes, used on every question.
- **Shuffled maps:** Maps fit after matching each 8B state with another question's fix.
- **Random noise:** A random direction of the same size, in the earlier runs.

### How we count right answers

The run files use a strict grader, `harness/audit_platos_key_scoring.py`. A reply counts only when it begins with an accepted country name, after dropping a leading "the city of", "the town of" or "the municipality of". So "the United States.", "the Philippines." and "the state of Rajasthan, India." all count as wrong.

`analysis/count_by_meaning.py` adds a second count. A reply is right when an accepted country name appears anywhere in its first line. The script only reads the frozen run files. Its limits are in the [Dec 11 report](reports/2026-12-11-counting-by-meaning.md).

### Results

Each 96-site cell shows the strict count, then the first-line count. The LRE questions come from the [LRE](https://lre.baulab.info/) landmark-to-country relation, and the sites come from UNESCO's World Heritage list. No test question was used in training.

| Test set | Run file | Qwen3-1.7B alone | With the 8B's fix | With the single fix | Qwen3-8B alone |
|---|---|---|---|---|---|
| 64 LRE questions | `lre_residual_map.jsonl` | 31 | 39 | 35 | 27 |
| 23 more LRE questions | `lre_residual_map_replication.jsonl` | 16 | 18 | 19 | 18 |
| 96 World Heritage sites | `lre_residual_map_estimators_run2.jsonl` (development) | 60 / 73 | 68 / 74 | 68 / 76 | 75 / 86 |
| 96 different sites | `lre_residual_map_estimators_run2.jsonl` (test) | 62 / 74 | 60 / 68 | 59 / 70 | 73 / 89 |
| 96 more sites, fixes rebuilt from up to 4 wordings | `lre_residual_map_target_variants_run2.jsonl` | 66 / 79 | 73 / 79 | 73 / 78 | 76 / 89 |

On the first 96 sites we also compared other ways of fitting the map, and the selection rule picked a rank-8 Procrustes map, which scored 70. On the next 96 it scored 60, below the 1.7B alone at 62.

### What we measured

- The 8B's fix beat the single fix by more than one answer only on the first 64 questions, 39 to 35. After that, under the strict grader, it scored 18 to 19, 68 to 68, 60 to 59 and 73 to 73.
- Counted by the first line, the 8B's fix changed the 1.7B's score by +1, −6 and 0 on the three sets of 96 sites.
- On the second 96 sites, the 8B's fix broke 11 replies that had the right country in the first line, and Qwen3-8B had the right country on all 11. The Maya Site of Copan went from "Honduras." to "Guatemala.", and the Badain Jaran Desert from "China." to "Mongolia.". The single fix broke 10 of those same 11 and no others.
- One of the 11, Vegaøyan, now reads "the Norwegian archipelago of the same name…". That still points to Norway, and the first-line count misses it because it looks for "Norway". Read by hand, both fixes broke the same 10 sites, and one of those, La Fortaleza going from "the United States." to "Puerto Rico.", is a judgment call.
- On the third set, two of the three shuffled maps scored higher than the rebuilt 8B's fix: 76 and 75 against 73 under the strict grader, and 81 and 79 against 79 by the first line.

### What we infer

- Most of the strict gains came from the 1.7B starting its reply with the country name, since the first-line count barely moved. Every training fix comes from a wording that ends right before the country, so it pushes the reply to start with one.
- The same push seems to cause some breaks. When the 1.7B already had the country, the fix often swapped in a neighbouring country or an old region instead, like "Etruria." for Italy.
- Across these sets, the 8B's hidden state for each question added nothing we could measure over one fix used on every question.

### What we don't know

- Why the same unchanged fix gained 8 answers on the first 96 sites and lost 2 on the next 96.
- Whether other relations, other layers or a larger training set would change this. 13 training questions pin down at most 12 directions of the map.
- How this behaves on new countries. The World Heritage sets don't share sites, but they can share countries.
- Anything about Plato's Key's own results. Their test replaces the hidden state at the subject's last token, while we add a predicted change at the prompt's last token.

## Video models: Qwen3-VL-8B and InternVL3.5-8B

We also tried the idea on two video models. They watch synthetic clips where two objects move one after the other and answer which one moved first, A or B. Every clip has a twin with the same frames and the two moves in the opposite order.

- [Dec 17](reports/2026-12-17-video-event-order-swaps.md): after layer 27, a rotation-and-scale map from Qwen's hidden state to InternVL's told each of 96 new clips from its twin, once we removed what changes with the scene and the answer letter. Swapping InternVL's own twin state into the last prompt token changed 1 of 62 answers after layer 27 and 57 of 62 after layer 35.
- [Dec 18](reports/2026-12-18-video-model-transfer.md): on 48 new scenes, moving InternVL's state halfway toward Qwen's mapped state fixed 14 of the 20 clips only Qwen got right, and broke none of InternVL's 169 right answers. A nudge that only points toward Qwen's letter, A or B, fixed 18 of the 20. Both ended at 183 of 192 right, because the letter-only nudge broke 4 right answers where Qwen was wrong.

So the two models' states line up on what happened, but what crossed between them was mostly Qwen's choice of letter. These are synthetic clips, and both models are built on Qwen3 language models, so this says little about real video or about models that share nothing.

The code is in `experiments/video_event_order`, and the run files are in `results/video_event_order`.

## Cyber reports: Zero-Cool-Mini and Qwen3-0.6B

We fit one rotate-and-scale map from Zero-Cool-Mini block 21 to Qwen3-0.6B block 24 on 53 CrowdStrike questions, then froze it. On 44 later questions from CISA and IC3, writing the mapped state into report-free Qwen scored 34 of 44. Qwen reading the report scored 22, Qwen without the report scored 13, and Zero-Cool scored 36. The letter-only control also scored 36, and the map was right on no question Zero-Cool missed. The harness marks that panel inconclusive.

A separate 25-question CrowdStrike panel scored 18 for the map and 19 for both Zero-Cool and the letter. It is not added to the 44. The write-up, the score files, the last-token states, and the frozen map are in the [Dec 21 report](reports/2026-12-21-eidos-cyber-report-transfer-heldout.md). Source PDFs and question text stay out of the repo. Recount with:

```bash
python experiments/cyber_report_transfer/recount.py
```

## Repo layout

- `reports/` has one write-up per step, with the setup, the rule for success fixed before each run, and the limits.
- `results/` has the raw JSON Lines output of each text run. Two stopped first attempts are kept as separate records. `results/video_event_order/` has the video run's JSON files. `results/cyber_report_transfer/` has the cyber-report score files, last-token states, and the frozen map.
- `harness/` has the text study's scripts as executed, their helper modules, the frozen inputs and a fetcher for the LRE files.
- `analysis/` has the text study's first-line recount.
- `experiments/video_event_order/` has the video study's code as run, its tests, and the scripts that export and recount its numbers.
- `experiments/cyber_report_transfer/` has the recount for the Zero-Cool to Qwen3-0.6B report. The producing model code stays in the Eidos repository.

Model weights aren't included. The text and video activation captures aren't included either. The cyber-report study does include its last-token states and the frozen map, because those files are the readings the report counts. The harness expects the pinned Hugging Face snapshots and the earlier frozen activation captures on a local CUDA machine.

## Run it

First fetch and check the LRE files:

```bash
python harness/fetch_lre_data.py
```

The fetcher only accepts files whose SHA-256 matches the frozen manifest. The live LRE endpoint has since changed `country_language.json`, so the fetcher currently stops at that file. For our runs, the cached 26-file dataset was checked against every manifest hash instead. The dataset itself stays out of the repo.

Then run a harness from the repo root with Python 3.12, PyTorch, Transformers, `safetensors` and the cached Qwen3 snapshots. For example, the map comparison:

```bash
python harness/test_lre_residual_map_estimators.py \
  --cache-dir /path/to/local/platos_key_capped_fit_captures \
  --output results/lre_residual_map_estimators.jsonl
```

Every harness refuses to overwrite an output file. The helper modules are copied unchanged from the original experiment, because they check the hashes of the frozen reports and inputs.

To recount the World Heritage runs by first line:

```bash
python analysis/count_by_meaning.py
```

For the video study, see [`experiments/video_event_order/README.md`](experiments/video_event_order/README.md). To recount every number in its two reports from the result files, with only NumPy:

```bash
python experiments/video_event_order/analysis/recount.py
```

For the cyber-report study, NumPy is enough:

```bash
python experiments/cyber_report_transfer/recount.py
```

Data terms and attribution are in [`DATA_SOURCES.md`](DATA_SOURCES.md), and file hashes are in `SHA256SUMS`.

## Provenance

- Text models: Qwen3-8B-Base revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`, and Qwen3-1.7B-Base revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`.
- Video models: Qwen/Qwen3-VL-8B-Instruct revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, and OpenGVLab/InternVL3_5-8B-HF revision `741a7d03020411e666c6109218ab71e08151ef86`.
- Cyber-report models: Blackfrost-AI/Zero-Cool-Mini revision `4e633872bc158a4d76b083ce7ec6d105ea9318f337a2be114ef23a61d368191e`, and Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`. Held-out plan SHA-256 `23c0e73509476bfcf29dafa195ce2f1c36c895dbeaad682c6c751c1766e56896`. Frozen map SHA-256 `591eb7bd5f400b52b18b634b0a77ae6a6946cde8df567c940231eab84ae0b56e`.
- LRE Relations data revision: `1b9ec3cf2b8368e42bde7e80fcef384312a6ec07`.
- UNESCO snapshot SHA-256: `75a318ffbcde03ed5298d389e08e4cee92abd3a0c632bf3f60e695ab15ca1842`.
- Earlier 96-site donor-contribution report SHA-256: `095eb41270abfbcb8373460884462e158c545ea174fd6f4d0b96739b5693d019`.

For background, see the Hazy Research [Plato's Key post](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key), the [Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987), the [LRE project](https://lre.baulab.info/) and the [UNESCO World Heritage dataset](https://data.unesco.org/explore/dataset/whc001/).
