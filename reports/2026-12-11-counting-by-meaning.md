# counting the World Heritage answers by meaning

**date:** 2026-12-11

**status:** a recount of three frozen runs. no new model run.

## why we recounted

every run in this repo grades replies with the same strict grader, `harness/audit_platos_key_scoring.py`. a reply counts only when it begins with an accepted country name, after dropping a leading "the city of", "the town of" or "the municipality of". so the 1.7B's " the United States." counts as wrong when the label is United States, and so does " the state of Rajasthan, India.".

that matters here, because every training fix comes from a wording that ends right before the country (`{site} is in the country of`). a fix like that can raise the strict score just by making the 1.7B start its reply with a country name. we wanted to know how often the reply names the right country at all.

## the rule

`analysis/count_by_meaning.py` counts a reply as right when any accepted country name for that site appears anywhere in its first line, ignoring case. it reads two frozen run files and changes nothing:

- `results/lre_residual_map_estimators_run2.jsonl`, for the first and second sets of 96 sites.
- `results/lre_residual_map_target_variants_run2.jsonl`, for the third set, where the fixes were rebuilt from up to four wordings.

the strict counts it prints are the stored `correct` fields, so they match the earlier reports.

## counts

each cell is strict, then first line, out of 96 sites.

| setup | first set | second set | third set |
|---|---|---|---|
| Qwen3-1.7B alone | 60 / 73 | 62 / 74 | 66 / 79 |
| with the 8B's fix | 68 / 74 | 60 / 68 | 73 / 79 |
| with the single fix | 68 / 76 | 59 / 70 | 73 / 78 |
| Qwen3-8B alone | 75 / 86 | 73 / 89 | 76 / 89 |

on the third set, the 8B's fix and the single fix are the versions rebuilt from up to four wordings. the three shuffled maps there scored 71 / 79, 76 / 81 and 75 / 79, and the 8B's fix from the single old wording scored 66 / 77.

## what the recount shows

these are measured, under the first-line rule.

- **first set:** the 8B's fix repaired 3 replies and broke 2, so +1. the single fix repaired 5 and broke 2, so +3.
- **second set:** the 8B's fix repaired 5 and broke 11, so −6. the single fix repaired 6 and broke 10, so −4. Qwen3-8B had the right country on all 11 of the replies the 8B's fix broke, and the single fix's 10 are all among those 11.
- **third set:** the rebuilt 8B's fix repaired 2 and broke 2, so 0. the rebuilt single fix repaired 1 and broke 2, so −1.

so the strict gains of +8 on the first set and +7 on the third mostly come from replies that already named the right country and now start with it, like Chichen-Itza going from "the Yucatan Peninsula of Mexico." to "Mexico.".

## the 11 replies the 8B's fix broke on the second set

each cell shows the first line of the reply, cut after the first sentence.

| site | 1.7B alone | with the 8B's fix | Qwen3-8B alone | single fix also broke it |
|---|---|---|---|---|
| Cultural Sites of Al Ain | the country of United Arab Emirates. | Oman. | the United Arab Emirates. | yes |
| Carolingian Westwork and Civitas Corvey | the modern-day state of Hesse, Germany. | the Kingdom of Westphalia. | Germany. | yes |
| Maya Site of Copan | Honduras. | Guatemala. | Honduras. | yes |
| Etruscan Necropolises of Cerveteri and Tarquinia | Italy. | Etruria. | Italy. | yes |
| Badain Jaran Desert | China. | Mongolia. | China. | yes |
| Garamba National Park | the Democratic Republic of the Congo. | Gabon. | the north-east of the Democratic Republic of the Congo, near the border with South Sudan. | yes |
| Vegaøyan, the Vega Archipelago | the North Atlantic Ocean, off the coast of Norway. | the Norwegian archipelago of the same name, … | the municipality of Vågsøy, in Rogaland county, Norway. | no |
| La Fortaleza and San Juan National Historic Site | the United States. | Puerto Rico. | the United States. | yes |
| Whale Sanctuary of El Vizcaino | the country of Mexico. | El Vizcaino, which is a municipality in … | Mexico. | yes |
| Carlsbad Caverns National Park | the state of New Mexico, USA. | New Mexico. | the United States, specifically in the state of New Mexico. | yes |
| Sheikh Safi al-din Khānegāh and Shrine Ensemble in Ardabil | the country of Iran. | Azerbaijan. | Iran. | yes |

read by hand, Vegaøyan still points to Norway through "Norwegian", so both fixes broke the same 10 sites. La Fortaleza is a judgment call, since Puerto Rico is a United States territory. the full replies are in the run file, and the script prints them.

## where the first-line rule can be wrong

- **it misses other word forms.** "Norwegian" doesn't contain "Norway", so Vegaøyan counts as broken.
- **it accepts a country named later in the line,** even when the reply starts badly. both fixes on the second set count as right for "Korea. Namhansanseong is a historical site in South Korea, …", and the 1.7B alone on the first set counts as right for the Tyre reply "the Mediterranean Sea, in the north of Africa, and is the capital of the country of Lebanon.".
- **a substring match could accept the wrong country,** for example "Somalia" for Mali. we listed every reply the rule accepts and the strict grader rejects, across all three sets and four setups, and found no case like that. most were openings like "the United States." and "the Philippines.", or a region followed by its country.

## what this means

these are inferred.

- most of what the strict grader showed as gains on the World Heritage sites came from the reply's opening words. counted by the first line, the 8B's fix moved the 1.7B by +1, −6 and 0.
- when the fixes broke a reply on the second set, they often put a neighbouring country, an old region or a state where the country had been.
- the single fix used on every question broke and repaired almost the same replies as the 8B's fix, so the 8B's hidden state for each question added nothing we could measure here.

## limits

- this is one relation, landmark to country, and three sets of 96 sites that can share countries.
- the first-line rule was written after the runs, to check the strict grader. no success rule was set for it in advance.
- every reply comes from one greedy run per setup, with Qwen3-8B-Base and Qwen3-1.7B-Base in bf16.
