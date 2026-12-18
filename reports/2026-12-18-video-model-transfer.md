# Moving Qwen3-VL's hidden state into InternVL3.5 mostly moved one letter

Dec 18 2026. Code: [`experiments/video_event_order`](../experiments/video_event_order). Run files: [`results/video_event_order`](../results/video_event_order). Every number below is printed by `experiments/video_event_order/analysis/recount.py`.

## Short version

We pushed Qwen3-VL-8B's hidden state into InternVL3.5-8B and fixed 14 of the 20 mistakes InternVL made that Qwen didn't, without breaking any of InternVL's 169 right answers. A single nudge that only points toward the letter Qwen picked, A or B, fixed 18 of the 20. So what crossed between the two models was mostly Qwen's choice of letter.

## The setup

Both models watch short synthetic clips where two objects move one after the other, and answer `Which object moved first? Reply with A or B.` The clips, prompt and models are the same as in the [Dec 17 report](2026-12-17-video-event-order-swaps.md), which found that the two models' hidden states line up on the order and that InternVL answers from its state at the last prompt token after layer 35.

- **Map:** a rotation plus one scale (a Procrustes map) from Qwen's state after layer 27 to InternVL's state after layer 35, both at the last prompt token. It was fit on the 320 fit clips. Qwen's site is where a simple readout of the order worked best on validation, and InternVL's site is where swapping in its own twin state changed its answers.
- **Nudge:** on each clip, InternVL's state moves halfway toward Qwen's mapped state for that same clip, right before it answers. Nothing else in InternVL changes.
- **Test set:** 48 scenes (192 clips) that no fitting or choice had touched.

On their own, InternVL got 169 of the 192 right and Qwen 162. On 20 clips only Qwen was right, and on 27 only InternVL was right.

## Checks on what the nudge carries

Each check is set to the same size as the real nudge on that clip.

- **Letter only:** one fixed direction learned from InternVL's own fit clips that points toward A or toward B, aimed at whichever letter Qwen picked. It carries nothing from the clip.
- **Another scene's state:** Qwen's mapped state from a different scene where Qwen picked the same letter, with two random pairings.
- **Random:** a random direction, with two seeds.

## Results

| Nudge, 48 new scenes | Fixed, of the 20 only Qwen got right | Broke, of InternVL's 169 right | Total right, of 192 |
|---|---|---|---|
| Qwen's state, same clip | 14 | 0 | 183 |
| Letter only | 18 | 4 | 183 |
| Qwen's state, another scene | 8 and 10 | 2 and 3 | 175 and 176 |
| Random | 0 and 0 | 2 and 0 | 167 and 169 |
| Linear map (ridge) instead of the rotation | 5 | 0 | 175 |
| Map our selection rule picked on validation | 0 | 5 | 164 |

The 24 earlier scenes (96 clips) used for choices gave the same order. Of the 15 clips only Qwen got right, the letter alone fixed 14, Qwen's state fixed 9, another scene's state fixed 8 and 9, and the random nudges fixed 0 and 1. None of these four nudges broke a right answer there.

## What we measured

- The letter-only nudge fixed 4 more of the 20 than Qwen's real state, and broke 4 of InternVL's right answers, all on clips where Qwen was wrong. On 3 of them InternVL switched to Qwen's wrong letter, and on 1 the A and B scores came out exactly tied. So both nudges ended at 183 of 192.
- Qwen's real state never pulled InternVL into one of Qwen's own mistakes. That is its one measured edge over the letter.
- Qwen's state from another scene, which shares only the letter with the clip, fixed 8 and 10 of the 20.

## What we infer

- What crossed between the two models was mostly Qwen's choice of letter, and little of what Qwen saw in the clip. The two models' states match on the order (Dec 17), but the part of Qwen's state that moves InternVL's answer is close to a single answer direction.
- The real state's edge on Qwen's wrong answers is consistent with it also carrying how sure Qwen was, since the letter-only nudge spends all of its size on the letter whether Qwen is sure or not. We haven't tested that directly.

## How the maps were chosen

The run froze its choices on the 24 validation scenes before opening the 48 test scenes. Its rule picked a ridge map for a second test not covered here, which moves InternVL toward the mapped difference between a clip and its twin, and a pullback map for the nudge above. The rotation and ridge maps were scheduled for the test set from the start as reference maps. On the test set, neither picked map beat all of its checks, and the pullback map's nudge fixed 0 of the 20. So the rotation results above come from a pre-planned reference map, and the maps our rule picked did not hold up.

## Delivery

The letter-only nudge matched the size of the real nudge within 0.3% on every clip. The vector InternVL actually received differed from the one requested by up to 6.9% for the real nudge and 5.6% for the letter-only nudge, most likely from bf16 rounding of the activation. That was above the run's 5% check on 14 of 192 clips for the real nudge (none of the 20) and on 62 of 192 for the letter-only nudge (1 of the 20).

## What we don't know

- Whether this holds on real video. These are synthetic clips with two moving objects.
- Whether it holds for models that share nothing. Both models are built on Qwen3 language models, InternVL3.5-8B on Qwen3-8B, so a shared answer direction may be easier to find here than between unrelated models.
- Whether a nudge at another layer or token would carry more of the clip.

## Files

- `result.json`: test-set answers for every nudge and check, per clip, with delivery records and the test repeat of the native swap.
- `transfer-validation.json`: the same for the 24 validation scenes, plus the maps the rule picked.
- `protocol.json`: model revisions, package versions and SHA-256 hashes of the exact source files. The files in `experiments/video_event_order` match these hashes.
