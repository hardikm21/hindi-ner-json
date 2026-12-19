# Hindi NER → JSON with a 1B open model, trained on noisy labels

Fine-tuning `google/gemma-3-1b-it` with LoRA to extract PER / ORG / LOC entities from Hindi sentences as
`{"entities": [{"text": "...", "type": "PER"}]}`, starting from machine-projected labels (`ai4bharat/naamapadam`, `hi`),
and measuring on the human-labelled test split whether the model actually got better.

**Author:** Hardik Mittal · **Resume:** [Google Drive](https://drive.google.com/file/d/1lSAniSwbO555pHxPPDclW7TZ_nr9Wx1r/view?usp=sharing) 
**Model (submitted):** [hardikm21/gemma-3-1b-it-hindi-ner-filtered-seed0](https://huggingface.co/hardikm21/gemma-3-1b-it-hindi-ner-filtered-seed0) · **Dataset:** [hardikm21/naamapadam-hi-ner-json](https://huggingface.co/datasets/hardikm21/naamapadam-hi-ner-json) 
Other runs: [filtered-seed1](https://huggingface.co/hardikm21/gemma-3-1b-it-hindi-ner-filtered-seed1) · [unfiltered-seed0 (ablation)](https://huggingface.co/hardikm21/gemma-3-1b-it-hindi-ner-unfiltered-seed0)

---

## TL;DR

* **Fine-tuning works, clearly.** On the 867 human-labelled test sentences the submitted model scores **entity F1 0.761** [95% CI 0.735–0.785], and a second seed scores 0.777 (mean **0.769 ± 0.011**). The best baseline (the same base model, 4-shot prompted) scores **0.417** [0.393–0.443]. The gain is **+0.345 F1, paired 95% CI [+0.315, +0.372]**, about 20× the seed-to-seed difference (0.016). Invalid JSON falls from 13.6% to 1.0%.
* **Filtering the noisy labels: a small, consistent precision gain, but not proven.** At the same seed, filtered data beats unfiltered by **+0.011 F1, paired CI [−0.005, +0.026]**. The CI includes 0, and the gap is smaller than the seed-to-seed difference, so I do **not** claim the filters improve F1. What is consistent: both filtered runs have higher precision (0.775/0.774 vs 0.750), with fewer false ORG (162/164 vs 190) and LOC (112/119 vs 135) entities. That is exactly where the rules removed noise.
* **The model trained on noisy labels matches or beats the labels themselves.** On the 357 test sentences that also carry a machine label, the machine labels score 0.771 F1 against the human labels. The fine-tuned filtered models score **0.769 and 0.794** on exactly those sentences, with **higher precision** (0.805 vs 0.760). The unfiltered model scores 0.749.
* **Biggest data finding:** 41% of the test sentences also occur in the validation split, so selecting checkpoints on raw validation would have been selection on test. All overlaps were removed (§2.2).

## 1. Results

Test split: 867 human-labelled sentences. Strict entity match. 95% CIs from 1,000 bootstrap resamples of test sentences.

| model | PER F1 | ORG F1 | LOC F1 | overall P | overall R | **overall F1** [95% CI] | invalid JSON |
|---|---|---|---|---|---|---|---|
| base, zero-shot | 0.325 | 0.286 | 0.321 | 0.321 | 0.304 | 0.313 [0.287, 0.338] | 31.5% |
| base, 4-shot (**baseline to beat**) | 0.440 | 0.407 | 0.391 | 0.425 | 0.409 | 0.417 [0.393, 0.443] | 13.6% |
| **fine-tuned, filtered data, seed 0 (submitted)** | **0.788** | **0.685** | **0.794** | 0.775 | 0.749 | **0.761** [0.735, 0.785] | 1.0% |
| fine-tuned, filtered data, seed 1 | 0.799 | 0.712 | 0.806 | 0.774 | 0.780 | 0.777 [0.755, 0.800] | 0.3% |
| fine-tuned, filtered (mean ± sd, 2 seeds) | 0.793 ± 0.008 | 0.699 ± 0.019 | 0.800 ± 0.009 | 0.774 ± 0.000 | 0.764 ± 0.022 | 0.769 ± 0.011 | 0.7% |
| ablation: fine-tuned, **unfiltered** data, seed 0 | 0.775 | 0.678 | 0.784 | 0.750 | 0.752 | 0.751 [0.725, 0.778] | 0.8% |

**Same-subset comparison with the training-label source** (the 357 test sentences that also appear, machine-labelled, in validation; `notebooks/05_error_sheet.ipynb`; reporting only):

| on the 357 shared sentences | PER F1 | ORG F1 | LOC F1 | overall P | overall R | overall F1 |
|---|---|---|---|---|---|---|
| machine labels (what the model was trained to imitate) | 0.786 | 0.697 | 0.826 | 0.760 | 0.782 | 0.771 |
| fine-tuned, filtered, seed 0 | 0.789 | 0.699 | 0.812 | **0.805** | 0.737 | 0.769 |
| fine-tuned, filtered, seed 1 | 0.824 | 0.725 | 0.826 | **0.806** | 0.781 | **0.794** |
| fine-tuned, unfiltered, seed 0 | 0.776 | 0.684 | 0.784 | 0.767 | 0.733 | 0.749 |

The filtered models are **more precise than the labels they learned from** (0.805 vs 0.760), and the unfiltered model is not (0.767). This is a second, independent sign that the filters remove the labeller's over-tagging. Like the ablation, it is suggestive rather than significant (one seed for unfiltered; 357 sentences).

Full table with per-type P/R: [`results/results_table.md`](results/results_table.md). All numbers: [`results/metrics_all.json`](results/metrics_all.json). The punctuation-tolerant score is **identical** to the strict score for every model, because the fine-tuned models reproduce the space-separated gold spelling (`पी . कुलकर्णी`) exactly.

**Is the gain larger than the noise?** Paired bootstrap over test sentences (2,000 resamples; both models scored on the same resampled sentences):

| comparison | ΔF1 | paired 95% CI | P(better) |
|---|---|---|---|
| fine-tuned seed 0 vs. 4-shot baseline | **+0.345** | [+0.315, +0.372] | 1.00 |
| fine-tuned seed 1 vs. 4-shot baseline | +0.360 | [+0.333, +0.387] | 1.00 |
| filtered vs. unfiltered, seed 0 (ablation) | +0.011 | [−0.005, +0.026] | 0.90 |
| seed 1 vs. seed 0 (seed noise) | +0.016 | [+0.001, +0.032] | 0.98 |

* **Fine-tuning vs. baseline:** yes, far beyond the noise. The CI is nowhere near 0, and the gain is ~20× the seed-to-seed difference.
* **Filtering:** **not shown.** The CI includes 0, and the effect (+0.011) is smaller than what changing the seed alone does (+0.016). An honest reading is "probably a small precision gain; would need more seeds per arm to confirm". Note also that the seed-to-seed difference is itself borderline significant on the same test set, which shows how wide the run-to-run spread is with 867 sentences.

### How predictions are scored
* **Parsing:** the first `{...}` object in the output is parsed. It is **valid** only if it has key `entities` → list of objects with a string `text` and `type` ∈ {PER, ORG, LOC}.
* **Invalid output** counts as *no entities*: every gold entity in that sentence is a false negative. The invalid rate is reported separately. In `predictions.jsonl`, invalid outputs are written as `{"entities": []}`, so re-scoring gives the same numbers.
* **Matching (primary, strict):** text and type must both match after Unicode NFC normalisation, trimming, and collapsing internal whitespace. No other normalisation.
* **Duplicates:** per sentence, gold and predictions are compared as **multisets**. TP = Σ min(gold count, pred count). A duplicated prediction of an entity that occurs once is 1 TP + 1 FP.
* **Averaging:** micro-averaged over the whole test set, per type and overall.
* **Secondary (punctuation-tolerant):** also removes spaces before `. , )` and after `(`, on both sides. Reason: gold text is tokens joined by spaces (`पी . कुलकर्णी`), and a model that writes `पी. कुलकर्णी` has found the right entity.
* **Gold for broken BIO:** 7 test rows have an `I-` tag that cannot continue an entity. These are converted leniently (the `I-` starts a new entity), the same as everywhere else.
* Code: [`src/scorer.py`](src/scorer.py). Sanity check: gold vs. gold scores 1.000 with 0/867 invalid.

## 2. Data: what I found and what I did

### 2.1 Dataset card vs. the data
| check | card / paper | actual data |
|---|---|---|
| test size | HF card: **437**; paper (Table 3) and assessment: 867 | **867** |
| train / validation size | 985,787 / 13,460 | same |
| splits are disjoint | implied | **No.** 357 test sentences (364 with near-duplicates) also occur in validation, and 16 (47) in train |
| empty sentences | not mentioned | 3 empty rows in the human-labelled **test** split (indices 156, 272, 331) |
| BIO well-formed | implied | broken sequences in train 3,825 · val 56 · **test 7** (the human gold has slips too, e.g. `एसएन`/B-PER followed by `आबिदी`/I-ORG) |
| sentence length | not mentioned | train/val hard-capped at **100 tokens**. The 103 train rows of exactly 100 tokens are several sentences glued together |
| loading | dataset script | only a loading script (unsupported in `datasets>=4`). I load HF's auto-converted Parquet branch; the label order is taken from the script |

| | train | validation | test |
|---|---|---|---|
| rows with no entity | 9.6% | 9.6% | 14.3% |
| mean / p95 tokens | 22.3 / 48 | 22.6 / 48 | 22.9 / 49 |
| PER / ORG / LOC share | 35 / 31 / 33% | 35 / 32 / 33% | **41 / 27 / 32%** |
| rows with Latin letters | 4.1% | 4.3% | 4.3% |

### 2.2 Overlap and duplicates (checked across all three splits)
Two keys: **exact** (NFC + whitespace) and **loose** (also strips punctuation incl. `।` and digits). The loose matches are real near-duplicates, e.g. the same sentence ending in `.` vs `।`, or with a different number.

| step | rows removed |
|---|---|
| validation rows that match test (exact or loose) | 364 |
| validation internal duplicates | 5 |
| train rows that match test | 80 |
| train rows that match (clean) validation | 2,454 |
| train internal duplicates | 22,374 |

**Consequence:** 41% of the test sentences are in the original validation split. Selecting a checkpoint on the raw validation split would have meant selecting on test sentences. Checkpoint selection uses only the cleaned validation split.

### 2.3 How noisy are the machine labels?
357 sentences carry both a machine label (validation) and a human label (test), which gives a direct measurement of the label noise. *This is used for reporting only: no rule was tuned on these sentences.*

* Only **200/357 (56%)** sentences have machine tags identical to the human tags.
* Scoring the machine labels as if they were predictions: **PER 0.786 · ORG 0.697 · LOC 0.826 · overall F1 0.771** (P 0.760, R 0.782). ORG is the noisiest type, mostly through over-labelling (precision 0.65).
* This gives a reference point: a model that perfectly imitated the machine labeller would score about 0.77.

### 2.4 Kinds of label error (examples from train)
I compared how often each heuristic fires on machine labels (train) vs. human labels (test). A high ratio means projection noise.

| probe | train % | test % | ratio | verdict | example (machine label) |
|---|---|---|---|---|---|
| postposition at an entity edge | 2.10 | 0.12 | ~17× | noise | `अंतरिक्ष विभाग में सचिव और` (ORG), `इलियाना डीक्रूज ) के` (PER) |
| very long span (≥6 tokens) | 4.09 | 1.04 | ~4× | mostly noise | `राजपत्रित अधिकारी संघ के अध्यक्ष श्री अमरसिंह परमार` (PER). But `सेंटर फॉर रिसर्च इन आर्ट ऑफ फिल्म एंड टेलीविजन` is a correct ORG |
| broken BIO | 0.38 | 0.81 | <1× | garbled where present | `, मसूरी में प्रशिक्षण ले` (PER) |
| honorific inside span | 1.83 | 0.92 | ~2× | **convention, not noise**: human annotators also include `श्री` sometimes | `श्री अहमद पटेल` (PER) |
| punctuation / digits in span | 5.05 | 4.84 | ~1× | normal Hindi (initials) | `पी . सी . अलेक्जेंडर` (PER) |
| Latin script in span | 2.20 | 1.61 | ~1.4× | wrong types, but not filterable | `ROC`, `UMTS` → ORG; `ट्वीट` → ORG |

**Common words projected as entities** (counts in a 200k-row train sample): `के` (a postposition) tagged 88×, `श्री` alone 98×, `राज्य`/`प्रदेश`/`केंद्र` (generic nouns), `राष्ट्रपति`/`प्रधानमंत्री` (titles), `भारतीय` ("Indian", an adjective) tagged LOC/ORG 535×, `शिवसेना` (a party) tagged PER 189×. The English NER tagged "Indian" or "the President", and word alignment carried the tag onto the Hindi word.

**Missed entities** are less of a problem than expected: 14 of 15 sampled "no-entity" train sentences really contain no named entity.

### 2.5 Rules applied (counts from `results/data_log.json`)

| rule | kind | what | rows removed / fixed |
|---|---|---|---|
| R1 | drop | empty rows and rows ≥100 tokens (glued fragments) | 98 removed |
| R2 | drop | broken BIO | 3,713 removed |
| R3 | drop | an entity starts/ends with a postposition or punctuation, or contains a bracket | 25,787 removed |
| R4 | drop | an entity ≥6 tokens with a function word inside (alignment overrun) | 12,155 removed |
| R5 | fix | remove one-word "entities" for words that, when used standalone, are tagged as an entity <25% of the time and tagged O otherwise (≥200 standalone uses): titles, adjectives, generic nouns, pronouns | 67,227 rows fixed (2,969 words, 73,576 labels removed) |
| R6 | fix | relabel minority types of strings seen ≥30 times when one type has ≥70% (e.g. `शिवसेना` → ORG) | 19,801 rows fixed (2,436 strings) |
| R7 | drop | chat-formatted example > 256 tokens | 948 of 42,000 sampled (filtered); 1,332 (unfiltered) |

Pool: 960,879 leak-free, de-duplicated rows → **919,126** after R1–R4. Only **4.3%** of rows were dropped, while R5/R6 corrected labels in ~9% of rows: the cleaning mostly *repairs* labels instead of discarding data.
R5 check: a random sample of 60 flagged words contained no clear named entity (4 rare-name homographs: `प्रिंस`, `तेज`, `स्वरूप`, `हीरो`). R6 trade-off: a correct minority label can be overwritten (`दिल्ली` as ORG = Delhi government), but those are ~1:100 against the majority.

**What the filters changed in the 40k training sample** (filtered vs. unfiltered, same size): ORG labels −14% (25,604 → 21,974) while PER/LOC barely move, which matches ORG being the noisiest type · rows with no entity 9.9% → 12.2% (a side effect of removing fake one-word entities, *not* tuned to the test's 14.3%) · entities per row 1.97 → 1.86.

Leakage checks (assertions, the notebook stops if any fails): 0 test sentences (exact or loose) in the filtered train, unfiltered train and selection-val sets; train ∩ selection-val = ∅; few-shot examples ∉ test.

Not filtered, on purpose: honorifics (the human convention is inconsistent), punctuation inside spans (legitimate initials), Latin-script entities.

### 2.6 How many rows and why
**40,000 training rows**, sampled uniformly from the filtered pool (seed 0), plus 500 clean validation rows for checkpoint selection.
* **Compute:** ~66 tokens per example, so ~2.6M tokens per epoch. On a T4 this trains in float32 and took **71–82 min per run**. Three runs (2 seeds + ablation) had to fit the free GPU quota, so 40k was the largest size that allowed the variance and ablation runs. (`TRAIN_ROWS` was not reduced.)
* **Need:** the model already knows Hindi. It has to learn an output format and the boundary conventions, which takes thousands of examples, not a million. With noisy labels, more data mostly means more noise to imitate.
* **No test-informed choices:** sampling is uniform. I did not re-balance types or empty rows towards the test distribution.

## 3. Model choice: `google/gemma-3-1b-it` (1.0B parameters, Gemma licence, research use allowed)

| model | params (card) | tokens / Hindi test sentence | tokens / word | chars / token |
|---|---|---|---|---|
| **google/gemma-3-1b-it** | 1.0B (1,012,931,712 incl. embeddings) | **28.9** | **1.26** | **3.89** |
| Qwen/Qwen3.5-0.8B | 0.8B | 47.3 | 2.06 | 2.37 |
| meta-llama/Llama-3.2-1B-Instruct | 1.23B | 59.3 | 2.58 | 1.90 |
| Qwen/Qwen3-1.7B | 1.7B | 102.4 | 4.46 | 1.10 |

* **Tokenizer:** Gemma's 262k vocabulary encodes a Hindi sentence in **3.5× fewer tokens than Qwen3-1.7B**, whose tokenizer falls back to near character-level for Devanagari. Fewer tokens mean faster training and inference, and an easier copying task (entity text must be reproduced exactly).
* **Size:** the largest eligible candidate (Qwen3-1.7B) loses its size advantage to the tokenizer. Gemma 4 E2B (5.1B total with embeddings) and Qwen3.5-2B (stated 2B) do not meet "< 2B".
* **Risk I had to handle:** Gemma 3 overflows in plain fp16, and the T4 has no bf16. Training goes through Unsloth, which detects this and trains Gemma 3 in float32 on the T4. Inference also runs in fp32. The cost is speed, not accuracy.

## 4. Training setup

| | value | why |
|---|---|---|
| method | LoRA, r=16, alpha=32, dropout 0, all q/k/v/o/gate/up/down projections | small adapter for a format + convention task; alpha = 2r |
| precision | float32 training (Unsloth's automatic path for Gemma 3 on a GPU without bf16); full-precision base, **not** 4-bit | fp16 overflows for Gemma 3 and the T4 has no bf16; a 1B model fits in fp32, so QLoRA would only add quantisation error |
| loss | answer tokens only (`train_on_responses_only`) | learn to produce the JSON, not the prompt |
| schedule | 1 epoch, LR 2e-4, cosine, 3% warmup, batch 16×2, AdamW 8-bit | one pass over noisy labels limits memorisation |
| max length | 256 tokens | p99 of chat-formatted examples is below this |
| checkpoint selection | entity F1 on 300 clean validation rows, every 250 steps | never on test |
| trainable parameters | 13,045,760 (1.29% of 1.01B) | |
| GPU / time | Tesla T4 (free tier). Training: **71.3 min** (seed 0), 70.9 min (seed 1), 82.3 min (unfiltered). Peak memory 9.1–9.3 GB | the unfiltered run is slower; its targets are longer (1.97 vs 1.86 entities per row). Not investigated further |

Run 3 (`unfiltered_seed0`) was trained in a separate free-tier Colab session under a second Google account (same Tesla T4, same notebook, same pinned versions), because the first account's daily GPU quota was used up.

**Checkpoint selection** (entity F1 on 300 clean validation rows; validation labels are machine labels):

| step | 250 | 500 | 750 | 1000 | 1250 |
|---|---|---|---|---|---|
| filtered seed 0: val F1 / val loss | 0.671 / 0.137 | 0.686 / 0.127 | 0.702 / 0.120 | 0.708 / 0.116 | **0.716** / 0.115 |
| filtered seed 1 | 0.674 / 0.144 | 0.693 / 0.128 | 0.706 / 0.120 | 0.736 / 0.115 | **0.741** / 0.115 |
| unfiltered seed 0 | 0.691 / 0.123 | 0.676 / 0.116 | 0.701 / 0.104 | 0.714 / 0.099 | **0.727** / 0.097 |

* All three runs selected the **last** checkpoint, and validation F1 was still rising. The model is probably under-trained at 40k rows × 1 epoch (see Next steps).
* The **unfiltered run has the lowest validation loss but not the best test F1.** The validation labels are unfiltered machine labels, so loss rewards imitating the labelling noise. This is why I select on entity F1, not on loss, and why a small hand-labelled validation set would be the most valuable addition.

![Training and validation loss, main run](results/loss_filtered_seed0.png)

## 5. Ablation: does filtering the labels help?
Same size (40k), same length bounds, same seed, same hyperparameters. **Only the noise rules R2–R6 are switched off.**
| | PER F1 | ORG F1 | LOC F1 | overall P | overall R | overall F1 | false positives (PER / ORG / LOC) |
|---|---|---|---|---|---|---|---|
| filtered, seed 0 | 0.788 | 0.685 | 0.794 | **0.775** | 0.749 | 0.761 | 146 / **162** / **112** |
| filtered, seed 1 | 0.799 | 0.712 | 0.806 | **0.774** | 0.780 | 0.777 | 156 / **164** / **119** |
| unfiltered, seed 0 | 0.775 | 0.678 | 0.784 | 0.750 | 0.752 | 0.751 | 159 / 190 / 135 |

* **Overall F1:** +0.011 for filtered (paired CI [−0.005, +0.026]). This is **not** significant, and it is smaller than the seed-to-seed difference.
* **Where the difference is:** precision. Both filtered runs make 15–26% fewer false ORG and LOC predictions than the unfiltered run, while recall is about the same. That matches what the rules did: R5 removed one-word labels on generic nouns like `सरकार`, `मंत्रालय` and `समिति` (mostly ORG), and the training sample has 14% fewer ORG labels.
* **Conclusion:** the filters push the model towards the human annotation convention for *what is not an entity*, but with one unfiltered seed I cannot separate a ~0.01 F1 effect from run-to-run noise. The cheapest next experiment is 2–3 more seeds per arm.

## 6. Error analysis (fine-tuned model, seed 0)
**Automatic categories** (every unmatched entity, submitted model). 381 of 867 sentences have at least one error, with 619 entity-level errors in total:

| category | count | share | PER / ORG / LOC | examples |
|---|---|---|---|---|
| spurious entity (predicted, no gold counterpart) | 215 | 35% | 57 / **103** / 55 | generic nouns still tagged: `विधानसभा`, `मंत्रालय`, `संघ` (ORG); `कश्मीर`, `भारत` (LOC). Some of these may be gold omissions |
| missed entity | 190 | 31% | 44 / **90** / 56 | abbreviations `आईपीएल`, `एससीसी` (ORG); names used as modifiers (`रायपुर तहसील`, `मुंबई चैप्टर`) |
| boundary only (span too long or too short, same type) | 107 | 17% | 45 / 23 / 39 | |
| boundary + wrong type | 32 | 5% | 5 / 13 / 14 | |
| wrong type (same text) | 32 | 5% | 4 / 13 / 15 | small towns as PER (`सुमावली`, `दिमनी`, `दहानू`); towns with power plants as ORG (`तलचर`, `रामागुण्डम`) |
| text not copied exactly | 34 | 5% | **21** / 9 / 4 | the model "corrects" spelling of names instead of copying (`हिमांंशी खुराना`, `दिव्यांका त्रिपाठी`) |
| invalid JSON (sentences) | 9 | 1% | | |

ORG is the weakest type on both sides of the error table (103 spurious, 90 missed), the same type that was noisiest in the training labels (§2.3).

**Manual reading of 40 random error sentences** (seed 0; every row with my category, a gold-correctness check and a note: [`results/error_sample_40.csv`](results/error_sample_40.csv)):

| kind of mistake | count (of 40) | examples | what would fix it |
|---|---|---|---|
| multi-word name split or merged | 10 | `जम्मू - कश्मीर` → `जम्मू` + `कश्मीर` (twice); `मेदांता अस्पताल` → `मेदांता`; `भारतीय कम्युनिस्ट पार्टी ( माले )` split at the bracket | keep hyphens/brackets inside names in training (rule R3 dropped rows with brackets inside entities, so the model never saw them); more examples of `X अस्पताल`/`X हाईकोर्ट` heads |
| title / designation convention | 7 | model includes `श्री`, `श्रीमति`, `एसडीपीओ`; gold includes `स्वामी`, `मां`, `जी`, `एसडीओ` but excludes `श्री`, `एसडीपीओ` | **the gold convention itself is inconsistent**: pick one rule (e.g. strip honorifics and designations) for training and scoring, or score both variants |
| generic noun / non-entity tagged | 7 | government schemes (`… योजना`) and court types tagged ORG; `ईशान कोण` (a vastu direction) as LOC; `चंद्रयान` (a space mission) as ORG | extend R5 to multi-word generic phrases; add negative examples |
| missed entity | 7 | names used as modifiers (`रायपुर तहसील`, `मुंबई चैप्टर`, `बिहार सरकार`); `विधान परिषद`, `हाई कोर्ट`; misspelled `सिक्कम` | data with names in modifier position; spelling-variant augmentation |
| gold label wrong (model arguably right) | 4 | gold `उभरे राम` includes a verb; an Act name labelled ORG; `मृतक संघ` (an organisation) not labelled; one of two `मंडी` labelled | report a hand-corrected test score; human labels are not error-free |
| text not copied exactly / hallucinated | 3 | `सीएचएल` for `एलसीएच`; `झंझा` for `झांसी`; `आरंभ रामचंद्र गुहा` adds a word | snap predicted spans to the nearest substring of the input, or constrained decoding |
| ORG ↔ LOC type convention | 2 | `भारत सरकार` (ORG) vs gold `भारत` (LOC), while gold tags `मोदी सरकार`/`केन्द्र सरकार` as ORG; college ORG vs hospital LOC in the same sentence | a written type guideline for institutions and governments |

**Gold quality:** 7 of the 40 sentences (18%) contain at least one clearly wrong or missing gold label (e.g. `उभरे राम`; `शृृंखला` "series" as LOC; `(हप्र)`, most likely a newspaper byline "हमारे प्रतिनिधि", labelled LOC). The convention for titles and for "X सरकार" also varies between sentences. So part of the remaining gap to 1.0 is in the test labels, not in the model.

**Main takeaway:** the biggest errors are *boundary conventions* (17 of 40: splits/merges plus titles), not failures to recognise names. Most are fixable with a consistent labelling convention and with keeping hyphens and brackets inside training entities.

## 7. Cost
| | value |
|---|---|
| tokens per Hindi test sentence (Gemma-3 tokenizer, non-empty sentences) | **29.0** (28.9 in the Day-1 measurement) |
| inference, full test split (867 sentences, fp32, greedy, batch 16, Tesla T4) | fine-tuned **378 s (436 ms/sentence)** · base 4-shot 624 s (720 ms) · base zero-shot 500 s (577 ms) |
| training, per run | 71–82 min on a T4, peak 9.1–9.3 GB |
| total GPU time for the project | ≈ 5 h (3 × training ≈ 3.7 h, checkpoint selection, baseline ≈ 19 min, test evaluation ≈ 19 min) |

The fine-tuned model is **~40% faster than the 4-shot baseline**: it needs no examples in the prompt and writes short JSON with no extra prose.

## 8. What did not work
* `load_dataset("ai4bharat/naamapadam", "hi")` fails with datasets ≥ 4 (script-based dataset). Pinning datasets<4 conflicts with TRL 1.x. Fix: the Parquet branch.
* Qwen3-1.7B was my first candidate until the tokenizer measurement (102 tokens/sentence).
* **R5, first version:** I compared one-word entity tags against *all* occurrences of a word. That flagged real names (`सिंह`, `गांधी`, `राहुल`, `शर्मा`, `बंगाल`), because they occur mostly inside multi-word names. I caught it by reading the word list, and fixed it by comparing only against standalone `O` uses.
* Plain HF fp16 training of Gemma 3 on a T4 overflows; Unsloth falls back to float32 on the T4, which is safe but slower.
* **Base model (prompting only):** 31.5% invalid JSON zero-shot (13.6% with 4 examples). Even valid outputs miss most entities in long sentences (e.g. 1 of 4+ entities found), invent spans (`चार राज्यों` "four states" as LOC), and tag concepts (`ब्रह्माण्ड` "universe" as LOC).
* **Validation loss as a selection signal:** the unfiltered run had the lowest validation loss but the lowest test F1, because the validation labels are noisy machine labels. Selection by entity F1 avoided this, but a noisy validation set remains a weak signal.
* **Rule R3 had a side effect:** dropping training rows whose entities contain brackets meant the model never saw names like `भारतीय कम्युनिस्ट पार्टी ( माले )`, and it now splits them at the bracket.
* **The filtering ablation was under-powered:** one seed per arm cannot resolve a ~0.01 F1 effect when two seeds of the same setup differ by 0.016.
* **Compute:** float32 training on a free T4 (~71 min per run) limited the experiment to 3 runs, and the Colab connection dropped mid-run once (the session kept training on the server; checkpoints every 250 steps were the safety net).

## 9. Next steps
**With one more week:** 2–3 more seeds per arm to settle the filtering question · more data or a second epoch, since validation F1 was still rising at the last checkpoint · hand-label ~300 validation sentences for honest checkpoint selection and to calibrate R5/R6 · snap predicted spans to the nearest substring of the input (fixes the 5% "not copied exactly" errors) · constrained JSON decoding to reach 0% invalid · learning curve (10k/20k/40k/80k) · confidence-based relabelling (train → predict on train → keep agreement).
**With a bigger GPU:** bf16 training (no fp16 workarounds), larger 2B-class models for comparison under the same tokenizer constraints, full-data runs with more epochs plus noise-robust losses, and the encoder baseline (MuRIL / IndicBERT token classification) for a speed/accuracy comparison.

## 10. Reproduce
1. Google Colab. Put `src/*.py` in `MyDrive/hindi-ner/src/` and add a Hugging Face **write** token as the Colab secret `HF_TOKEN` (accept the Gemma licence first).
2. `notebooks/01_data.ipynb` (CPU): audit, rules, publishes the dataset.
3. `notebooks/02_baseline.ipynb` (T4): base model zero-/4-shot.
4. `notebooks/03_train.ipynb` (T4): run 3× (`filtered_seed0`, `filtered_seed1`, `unfiltered_seed0`); each publishes its adapter.
5. `notebooks/04_eval.ipynb` (T4): scores the **published adapters** and writes `predictions.jsonl`, tables and error analysis.
6. `notebooks/05_error_sheet.ipynb` (CPU): writes the 40-sentence error-reading sheet and the same-subset comparison with the machine labeller.

`notebooks/03_train_kaggle.ipynb` is the same training notebook adapted for Kaggle (Kaggle secrets, no Google Drive), as a fallback when the Colab quota runs out.

**Repository layout:** `src/` (scorer, data helpers, prompt + inference) · `notebooks/` (01–05, saved **with their outputs**; `notebooks/03_train.ipynb` is the clean template, and `notebooks/executed/` holds the executed training runs for seed 1 and the unfiltered ablation. Seed 0's run was overwritten in Colab by the seed-1 run, but its full log, loss history and checkpoint selection are in `results/run_filtered_seed0.json`) · `results/` (all logs, metrics, raw test outputs, loss curves) · `predictions.jsonl` (submitted model, one line per test row, in test order).

**Test scores from the published adapter only:** run notebook 04 (it loads `google/gemma-3-1b-it` + the adapter from the Hub and uses `src/infer.py` + `src/scorer.py`).

Pinned versions: `unsloth==2026.12.10 unsloth_zoo==2026.12.8 transformers==5.18.0 trl==1.20.0 peft==0.22.0 bitsandbytes==0.51.0 accelerate==1.16.0 datasets==4.8.5`.

## 11. Resources and tools used
* Data: Mhaske et al., *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages* (ACL 2023), arXiv:2212.10168; HF dataset `ai4bharat/naamapadam`.
* Model: Gemma Team, *Gemma 3 Technical Report* (2025); `google/gemma-3-1b-it` model card.
* LoRA: Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021).
* Training: Unsloth (Gemma 3 fine-tuning notebooks and fp16 notes, unsloth.ai/docs); Hugging Face TRL `SFTTrainer`, PEFT, Transformers.
* Evaluation: CoNLL-2003 exact-match entity scoring (Tjong Kim Sang & De Meulder, 2003); `seqeval` conventions; bootstrap confidence intervals (Efron & Tibshirani, 1993; Koehn, 2004 for paired bootstrap).
* **AI assistance:** I used Claude (Anthropic) to help plan the pipeline, write and debug code, and check library versions. Every data decision, number and conclusion in this report was checked by running the code in this repository, and I can explain each step.
