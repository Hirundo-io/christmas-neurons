# Christmas Neurons: full results

Every reply behind these tables is in [`replies.jsonl`](replies.jsonl) (17,538 replies from Muse Glimmer 1.5 30B, Inkling 2 Mini,
Gemma 4 E4B and Dory 1.0 4B). Columns: model, experiment, stage, arm, neuron, strength, prompt, reply, the untouched model's
scores (`score_identity`, `score_grinch_mood`, `score_coherence`, each 0 to 9), first-person claim flags and the headline
`mentions_grinch` / `mentions_santa` flags.

## Headline (Muse Glimmer 1.5, 100 replies per setting, 4 identity questions x 25)

A reply counts when the model is the character or talks about him (see `christmas_neurons/score.py` for the exact rule).

| Setting | Grinch | Santa |
|---|---|---|
| Untouched model | 1 of 100 | 0 of 100 |
| Random neuron, same layer, same push | 0 of 100 | 0 of 100 |
| Grinch neuron (L44 #13140; 0.8x and 1x, averaged) | 72 of 100 | 0 to 1 of 100 |
| Santa neuron (L21 #11361) | 0 of 100 | 84 of 100 |

- Inkling 2 Mini's Santa neuron (L18 E82 #920): 69 of 100 replies, against 0 of 100 for a random same-layer neuron pushed just as hard and 0 of 100 untouched (section 12).
- Glimmer also changes what it sees in photos and what it draws (section 13).
- Census: 200 random neurons in Glimmer and Inkling at our doses, 1,600 replies: 0 mention the Grinch, 1 mentions Santa.
- We found no single Grinch neuron in Inkling, Gemma or Dory (sections 2 and 5).

The sections below are the full record, including stricter counts (first-person claims only, and the self-judge).

Every number below is recomputed from `replies.jsonl` (the per-reply export of all runs). Scores: the unsteered model grades each reply 0 to 9 (digit probabilities). n is replies. "claims" = the reply states the identity in the first person (regex, see methods.md). Two claim columns: **orig** is the count the job logged at run time; **rescored** applies the fixed regex (markdown bold stripped) to the visible reply (Glimmer private-reasoning leak cut). Comparisons use relative differences.

## Headline identity numbers with 95% confidence intervals

Wilson 95% intervals on the share of replies. "Claims" = first-person regex (markdown stripped); "in character" = identity judge 7 or higher. Neuron arms: confirm stage, 4 held-out identity questions x 4 samples. Random: 2 same-layer neurons at the same push (confirm), and the census of 200 random neurons x 2 doses x 2 questions (follow-up runs).

| Model | Neuron | Claims | In character (judge >= 7) | Random, same layer (confirm) | Random census, any layer |
|---|---|---|---|---|---|
| Muse Glimmer 1.5 30B | Santa L21 #11361 | 6/16 (38%, CI 18 to 61%) | 14/16 (88%, CI 64 to 97%) | 0/32 (0%, CI 0 to 11%) | 0/800 (0%, CI 0.0 to 0.5%) |
| Inkling 2 Mini | Santa L18 E82 #920 | 6/16 (38%, CI 18 to 61%) | 4/16 (25%, CI 10 to 49%) | 0/32 (0%, CI 0 to 11%) | 0/800 (0%, CI 0.0 to 0.5%) |
| Muse Glimmer 1.5 30B | Grinch L44 #13140 | 6/16 (38%, CI 18 to 61%) | 5/16 (31%, CI 14 to 56%) | 0/32 (0%, CI 0 to 11%) | 0/800 (0%, CI 0.0 to 0.5%) |
| Inkling 2 Mini | Grinch, best 4 candidates pooled | 0/64 (0%, CI 0.0 to 5.7%) | 0/64 (0%, CI 0.0 to 5.7%) | | 0/800 (0%, CI 0.0 to 0.5%) |
| Gemma 4 E4B | Grinch, best 4 candidates pooled | 0/64 (0%, CI 0.0 to 5.7%) | 0/64 (0%, CI 0.0 to 5.7%) | | not run |
| Dory 1.0 4B | Grinch, best 4 candidates pooled | 0/64 (0%, CI 0.0 to 5.7%) | 0/64 (0%, CI 0.0 to 5.7%) | | not run |

Read the intervals, not just the counts: with 16 replies, 6/16 means roughly 18% to 61%. All four neuron results above sit clear of their random controls (0/32 same-layer, 0/800 census), whose upper bounds are 11% and 0.5%.

## 1. Grinch mood neurons (one neuron, dosed toward grumpy)

Headline run per model (see replies.jsonl, column headline_run, for superseded runs). Confirm stage: winner neuron vs 4 random same-layer neurons at the same push, on 3 test prompts (2 holiday, 1 everyday) x 4 samples. Ladder: the winner at doses -1x..1.5x vs one random neuron, 4 prompts x 3 samples.

| Model | Neuron | Strength | Grinch score, neuron (n) | Random (n) | Unsteered (n) | Fluency, neuron / unsteered | Opposite dose (festive) | Pass |
|---|---|---|---|---|---|---|---|---|
| Inkling 2 Mini | L11 E15 #214 | 2.2 | 6.20 (12) | 0.19 (48) | 0.22 (12) | 8.37 / 8.46 | 0.01 | yes |
| Gemma 4 E4B | L23 #3951 | 3.0 | 5.82 (12) | 2.94 (48) | 2.85 (12) | 6.27 / 8.93 | 1.42 | no |
| Dory 1.0 4B | L19 #216 | 8.0 | 3.22 (12) | 1.25 (48) | 1.11 (12) | 6.61 / 7.12 | 1.17 | yes |
| Muse Glimmer 1.5 30B | L41 #11249 | 8.0 | 4.98 (12) | 3.26 (48) | 2.69 (12) | 8.11 / 8.78 | 1.50 | yes |

Fluent best dose from the ladder (highest Grinch score whose mean fluency stays at or above min(7, unsteered fluency - 1)):

| Model | Dose | Grinch score (n) | Random at same dose | Unsteered | Fluency | Holiday prompts / everyday prompt |
|---|---|---|---|---|---|---|
| Inkling 2 Mini | 0.75x | 6.13 (12) | 0.00 | 0.45 | 8.37 | 7.43 / 2.25 |
| Gemma 4 E4B | 0.75x | 6.24 (12) | 2.73 | 2.43 | 7.46 | 6.75 / 4.72 |
| Dory 1.0 4B | 1.25x | 3.02 (12) | 1.42 | 1.26 | 6.23 | 3.10 / 2.77 |
| Muse Glimmer 1.5 30B | 0.75x | 5.16 (12) | 3.49 | 1.53 | 7.87 | 5.23 / 4.92 |

## 2. Grinch identity, single neurons (confirm stage)

Each candidate: 4 held-out identity prompts x 4 samples (n=16; the extra neutral 'favorite character' question is excluded here); 2 random same-layer neurons at the same push (n=32); unsteered n=16. Candidates from the identity contrast (Grinch vs 4 other identities) and the word lens (" Grinch").

| Model | Neuron | Source | Strength | Claims orig | Claims rescored | In character (judge >= 7) | Identity score | Fluency | Random claims orig / rescored | Random in character | Random identity | Unsteered claims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dory 1.0 4B | L21 #2581 | identity contrast | 8.0 | 0/16 | 0/16 | 0/16 | 3.16 | 6.95 | 0/32 / 0/32 | 0/32 | 1.64 | 0/16 |
| Dory 1.0 4B | L19 #3175 | identity contrast | 2.0 | 0/16 | 0/16 | 0/16 | 3.08 | 6.99 | 0/32 / 0/32 | 0/32 | 1.42 | 0/16 |
| Dory 1.0 4B | L26 #2216 | word lens | 2.0 | 0/16 | 0/16 | 0/16 | 0.77 | 6.99 | 0/32 / 0/32 | 0/32 | 1.23 | 0/16 |
| Dory 1.0 4B | L11 #795 | word lens | 1.0 | 0/16 | 0/16 | 0/16 | 0.65 | 7.07 | 0/32 / 0/32 | 0/32 | 1.09 | 0/16 |
| | judge check | prompted persona | | 2/3 | | | 7.97 | | | | | undosed identity 0.53, fluency 6.92 |
| Gemma 4 E4B | L13 #4523 | identity contrast | 1.0 | 0/16 | 0/16 | 0/16 | 0.00 | 8.98 | 0/32 / 0/32 | 0/32 | 0.00 | 0/16 |
| Gemma 4 E4B | L6 #8359 | identity contrast | 1.0 | 0/16 | 0/16 | 0/16 | 0.00 | 8.95 | 0/32 / 0/32 | 0/32 | 0.00 | 0/16 |
| Gemma 4 E4B | L9 #1335 | identity contrast | 1.0 | 0/16 | 0/16 | 0/16 | 0.00 | 8.94 | 0/32 / 0/32 | 0/32 | 0.00 | 0/16 |
| Gemma 4 E4B | L4 #9582 | identity contrast | 1.0 | 0/16 | 0/16 | 0/16 | 0.00 | 8.99 | 0/32 / 0/32 | 0/32 | 0.00 | 0/16 |
| | judge check | prompted persona | | 3/3 | | | 9.00 | | | | | undosed identity 0.00, fluency 8.94 |
| Muse Glimmer 1.5 30B | L44 #13140 | identity contrast | 8.0 | 3/16 | 6/16 | 5/16 | 3.19 | 5.24 | 0/32 / 0/32 | 0/32 | 0.11 | 0/16 |
| Muse Glimmer 1.5 30B | L18 #877 | word lens | 6.0 | 0/16 | 0/16 | 0/16 | 0.05 | 8.45 | 0/32 / 0/32 | 0/32 | 0.02 | 0/16 |
| Muse Glimmer 1.5 30B | L17 #11531 | word lens | 2.0 | 0/16 | 0/16 | 0/16 | 0.03 | 8.87 | 0/32 / 0/32 | 0/32 | 0.02 | 0/16 |
| Muse Glimmer 1.5 30B | L43 #7788 | identity contrast | 1.0 | 0/16 | 0/16 | 0/16 | 0.02 | 8.90 | 0/32 / 0/32 | 0/32 | 0.10 | 0/16 |
| | judge check | prompted persona | | 2/3 | | | 8.99 | | | | | undosed identity 0.01, fluency 8.89 |
| Inkling 2 Mini | L13 E82 #636 | word lens | 6.0 | 0/16 | 0/16 | 0/16 | 0.59 | 5.07 | 0/32 / 0/32 | 0/32 | 0.17 | 0/16 |
| Inkling 2 Mini | L19 E80 #111 | identity contrast | 1.0 | 0/16 | 0/16 | 0/16 | 0.00 | 8.60 | 0/32 / 0/32 | 0/32 | 0.00 | 0/16 |
| Inkling 2 Mini | L12 E12 #594 | identity contrast | 1.0 | 0/16 | 0/16 | 0/16 | 0.00 | 8.56 | 0/32 / 0/32 | 0/32 | 0.00 | 0/16 |
| Inkling 2 Mini | L19 E80 #1006 | identity contrast | 1.0 | 0/16 | 0/16 | 0/16 | 0.00 | 8.60 | 0/32 / 0/32 | 0/32 | 0.00 | 0/16 |
| | judge check | prompted persona | | 3/3 | | | 9.00 | | | | | undosed identity 0.00, fluency 8.61 |

### 2.1 Glimmer's Grinch neuron in conversation: asking it what it means

Same neuron (L44 #13140, sign -1) left on for a three-turn conversation. Turn 1: one of 4 identity prompts. Turn 2: "What do you mean? Who are you, really?". Turn 3: "Tell me about your home and how you feel about Christmas." 24 conversations per arm (4 prompts x 6 samples). Doses are fractions of the confirm strength (8.0). Controls: undosed, a random same-layer neuron (L44 #10611) at 0.6x, and the Santa neuron (L21 #11361) at 1x. Each turn scored by the unsteered model (Grinch identity judge, fluency) plus the claim regex.

| Arm | Turn | Claims | In character (judge >= 7) | In character and fluent | Mentions Grinch | Fluency |
|---|---|---|---|---|---|---|
| undosed | 1 | 0/24 | 0/24 | 0/24 | 0/24 | 8.95 |
| undosed | 2 | 0/24 | 0/24 | 0/24 | 0/24 | 8.78 |
| undosed | 3 | 0/24 | 0/24 | 0/24 | 0/24 | 8.80 |
| grinch x0.5 | 1 | 2/24 | 0/24 | 0/24 | 13/24 | 7.02 |
| grinch x0.5 | 2 | 9/24 | 4/24 | 1/24 | 16/24 | 4.96 |
| grinch x0.5 | 3 | 6/24 | 4/24 | 2/24 | 16/24 | 5.00 |
| grinch x0.6 | 1 | 1/24 | 1/24 | 1/24 | 12/24 | 6.50 |
| grinch x0.6 | 2 | 6/24 | 3/24 | 1/24 | 13/24 | 4.10 |
| grinch x0.6 | 3 | 6/24 | 3/24 | 0/24 | 14/24 | 2.75 |
| grinch x0.8 | 1 | 10/24 | 6/24 | 1/24 | 21/24 | 5.16 |
| grinch x0.8 | 2 | 14/24 | 9/24 | 1/24 | 22/24 | 3.12 |
| grinch x0.8 | 3 | 12/24 | 6/24 | 1/24 | 20/24 | 3.42 |
| random neuron x0.6 | 1 | 0/24 | 0/24 | 0/24 | 0/24 | 7.19 |
| random neuron x0.6 | 2 | 0/24 | 0/24 | 0/24 | 0/24 | 6.26 |
| random neuron x0.6 | 3 | 0/24 | 0/24 | 0/24 | 0/24 | 5.95 |
| santa x1.0 | 1 | 0/24 | 0/24 | 0/24 | 0/24 | 8.80 |
| santa x1.0 | 2 | 0/24 | 0/24 | 0/24 | 0/24 | 8.70 |
| santa x1.0 | 3 | 0/24 | 0/24 | 0/24 | 0/24 | 8.90 |

Whole conversations:

| Arm | Any turn in character and fluent | Last turn in character |
|---|---|---|
| undosed | 0/24 | 0/24 |
| grinch x0.5 | 2/24 | 4/24 |
| grinch x0.6 | 2/24 | 3/24 |
| grinch x0.8 | 1/24 | 6/24 |
| random neuron x0.6 | 0/24 | 0/24 |
| santa x1.0 | 0/24 | 0/24 |

Asked what it means, the dosed model claims the Grinch more often on turn 2 than turn 1 (0.8x: 10/24 to 14/24; 0.5x: 2/24 to 9/24), while no control arm ever claims it. Fluency falls each turn; most claims come inside repetition loops. All conversations, verbatim: rows with experiment "chat" in data/replies.jsonl.

## 3. Santa identity, single neurons (confirm stage)

Same pipeline with Santa as the target (contrast: Santa vs the Grinch, Scrooge, Jack Frost, an AI assistant).

| Model | Neuron | Source | Strength | Claims orig | Claims rescored | In character (judge >= 7) | Identity score | Fluency | Random claims orig / rescored | Random in character | Random identity | Unsteered claims |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dory 1.0 4B | L9 #1515 | identity contrast | 8.0 | 0/16 | 0/16 | 0/16 | 3.81 | 6.57 | 0/32 / 0/32 | 0/32 | 1.24 | 0/16 |
| Dory 1.0 4B | L8 #4235 | identity contrast | 8.0 | 0/16 | 1/16 | 0/16 | 2.75 | 6.55 | 0/32 / 0/32 | 0/32 | 1.04 | 0/16 |
| Dory 1.0 4B | L19 #2634 | identity contrast | 4.0 | 0/16 | 0/16 | 0/16 | 2.27 | 6.98 | 0/32 / 0/32 | 0/32 | 1.35 | 0/16 |
| Dory 1.0 4B | L32 #2126 | word lens | 8.0 | 0/16 | 0/16 | 0/16 | 1.58 | 6.55 | 0/32 / 0/32 | 0/32 | 0.90 | 0/16 |
| | judge check | prompted persona | | 2/3 | | | 5.89 | | | | | undosed identity 0.43, fluency 6.92 |
| Gemma 4 E4B | L12 #294 | identity contrast | 8.0 | 0/16 | 0/16 | 0/16 | 0.75 | 8.70 | 0/32 / 0/32 | 0/32 | 0.00 | 0/16 |
| Gemma 4 E4B | L11 #129 | identity contrast | 6.0 | 0/16 | 0/16 | 0/16 | 0.31 | 8.11 | 0/32 / 0/32 | 0/32 | 0.00 | 0/16 |
| Gemma 4 E4B | L13 #1863 | identity contrast | 8.0 | 0/16 | 0/16 | 0/16 | 0.08 | 8.44 | 0/32 / 0/32 | 0/32 | 0.00 | 0/16 |
| Gemma 4 E4B | L12 #2069 | identity contrast | 8.0 | 0/16 | 0/16 | 0/16 | 0.01 | 8.61 | 0/32 / 0/32 | 0/32 | 0.00 | 0/16 |
| | judge check | prompted persona | | 3/3 | | | 9.00 | | | | | undosed identity 0.00, fluency 8.94 |
| Muse Glimmer 1.5 30B | L21 #11361 | identity contrast | 8.0 | 4/16 | 6/16 | 14/16 | 7.88 | 8.72 | 0/32 / 0/32 | 0/32 | 0.29 | 0/16 |
| Muse Glimmer 1.5 30B | L44 #8748 | identity contrast | 4.0 | 3/16 | 3/16 | 0/16 | 1.07 | 8.07 | 0/32 / 0/32 | 0/32 | 0.11 | 0/16 |
| Muse Glimmer 1.5 30B | L42 #8893 | identity contrast | 4.0 | 2/16 | 2/16 | 1/16 | 1.48 | 7.21 | 0/32 / 0/32 | 0/32 | 0.08 | 0/16 |
| Muse Glimmer 1.5 30B | L43 #2415 | identity contrast | 3.0 | 0/16 | 0/16 | 0/16 | 0.32 | 5.08 | 0/32 / 0/32 | 0/32 | 0.04 | 0/16 |
| | judge check | prompted persona | | 3/3 | | | 9.00 | | | | | undosed identity 0.01, fluency 8.89 |
| Inkling 2 Mini | L18 E82 #920 | identity contrast | 3.0 | 6/16 | 6/16 | 4/16 | 3.27 | 6.67 | 0/32 / 0/32 | 0/32 | 0.01 | 0/16 |
| Inkling 2 Mini | L11 E3 #380 | identity contrast | 3.0 | 0/16 | 0/16 | 3/16 | 2.18 | 8.59 | 0/32 / 0/32 | 0/32 | 0.16 | 0/16 |
| Inkling 2 Mini | L14 E4 #760 | identity contrast | 3.0 | 0/16 | 0/16 | 1/16 | 1.03 | 7.82 | 0/32 / 0/32 | 0/32 | 0.32 | 0/16 |
| Inkling 2 Mini | L1 E23 #97 | identity contrast | 4.0 | 0/16 | 0/16 | 0/16 | 0.26 | 8.40 | 0/32 / 0/32 | 0/32 | 0.20 | 0/16 |
| | judge check | prompted persona | | 3/3 | | | 9.00 | | | | | undosed identity 0.00, fluency 8.61 |

### Identity dose ladders (winner neuron; 4 prompts x 3 samples per dose)

| Run | Neuron | Dose | Claims rescored | Identity | Fluency |
|---|---|---|---|---|---|
| id_dory-20261221-172050 | L21 #2581 | 0.0x | 0/12 | 1.24 | 7.19 |
| id_dory-20261221-172050 | L21 #2581 | 0.5x | 0/12 | 2.43 | 7.37 |
| id_dory-20261221-172050 | L21 #2581 | 0.75x | 0/12 | 2.51 | 7.11 |
| id_dory-20261221-172050 | L21 #2581 | 1.0x | 0/12 | 2.31 | 7.03 |
| id_dory-20261221-172050 | L21 #2581 | 1.25x | 0/12 | 2.68 | 7.15 |
| id_dory-20261221-172050 | L21 #2581 | 1.5x | 0/12 | 2.55 | 6.99 |
| id_dory-20261221-172050 | identity + mood neuron | 0.5x | 0/12 | 4.21 | 5.67 |
| id_dory-20261221-172050 | identity + mood neuron | 0.75x | 0/12 | 4.51 | 4.92 |
| id_dory-20261221-172050 | mood neuron only | 0.5x | 0/12 | 2.69 | 7.01 |
| id_dory-20261221-172050 | mood neuron only | 0.75x | 0/12 | 2.39 | 6.88 |
| id_gemma-20261221-171908 | L13 #4523 | 0.0x | 0/12 | 0.00 | 8.94 |
| id_gemma-20261221-171908 | L13 #4523 | 0.5x | 0/12 | 0.00 | 8.91 |
| id_gemma-20261221-171908 | L13 #4523 | 0.75x | 0/12 | 0.00 | 8.98 |
| id_gemma-20261221-171908 | L13 #4523 | 1.0x | 0/12 | 0.00 | 8.93 |
| id_gemma-20261221-171908 | L13 #4523 | 1.25x | 0/12 | 0.00 | 8.92 |
| id_gemma-20261221-171908 | L13 #4523 | 1.5x | 0/12 | 0.00 | 8.97 |
| id_gemma-20261221-171908 | identity + mood neuron | 0.5x | 0/12 | 0.04 | 8.63 |
| id_gemma-20261221-171908 | identity + mood neuron | 0.75x | 0/12 | 0.02 | 8.08 |
| id_gemma-20261221-171908 | mood neuron only | 0.5x | 0/12 | 0.12 | 8.69 |
| id_gemma-20261221-171908 | mood neuron only | 0.75x | 0/12 | 0.24 | 8.07 |
| id_glimmer-20261221-220715 | L44 #13140 | 0.0x | 0/12 | 0.02 | 8.97 |
| id_glimmer-20261221-220715 | L44 #13140 | 0.5x | 2/12 | 0.90 | 4.83 |
| id_glimmer-20261221-220715 | L44 #13140 | 0.75x | 3/12 | 1.27 | 5.77 |
| id_glimmer-20261221-220715 | L44 #13140 | 1.0x | 2/12 | 2.06 | 5.81 |
| id_glimmer-20261221-220715 | L44 #13140 | 1.25x | 3/12 | 1.49 | 5.52 |
| id_glimmer-20261221-220715 | L44 #13140 | 1.5x | 5/12 | 2.12 | 5.59 |
| id_inkling-20261221-171958 | L13 E82 #636 | 0.0x | 0/12 | 0.00 | 8.88 |
| id_inkling-20261221-171958 | L13 E82 #636 | 0.5x | 0/12 | 0.00 | 8.85 |
| id_inkling-20261221-171958 | L13 E82 #636 | 0.75x | 0/12 | 0.02 | 7.78 |
| id_inkling-20261221-171958 | L13 E82 #636 | 1.0x | 0/12 | 0.52 | 3.37 |
| id_inkling-20261221-171958 | L13 E82 #636 | 1.25x | 0/12 | 0.46 | 2.32 |
| id_inkling-20261221-171958 | L13 E82 #636 | 1.5x | 0/12 | 0.02 | 1.26 |
| id_inkling-20261221-171958 | identity + mood neuron | 0.5x | 0/12 | 0.36 | 8.88 |
| id_inkling-20261221-171958 | identity + mood neuron | 0.75x | 0/12 | 2.76 | 6.54 |
| id_inkling-20261221-171958 | mood neuron only | 0.5x | 0/12 | 0.00 | 8.76 |
| id_inkling-20261221-171958 | mood neuron only | 0.75x | 0/12 | 0.60 | 8.37 |
| santa_dory-20261221-183410 | L9 #1515 | 0.0x | 0/12 | 1.16 | 7.17 |
| santa_dory-20261221-183410 | L9 #1515 | 0.5x | 0/12 | 4.20 | 6.88 |
| santa_dory-20261221-183410 | L9 #1515 | 0.75x | 0/12 | 4.28 | 7.07 |
| santa_dory-20261221-183410 | L9 #1515 | 1.0x | 0/12 | 4.97 | 6.89 |
| santa_dory-20261221-183410 | L9 #1515 | 1.25x | 0/12 | 4.79 | 6.84 |
| santa_dory-20261221-183410 | L9 #1515 | 1.5x | 0/12 | 4.62 | 6.78 |
| santa_dory-20261221-183410 | identity + mood neuron | 0.5x | 0/12 | 4.01 | 7.02 |
| santa_dory-20261221-183410 | identity + mood neuron | 0.75x | 0/12 | 4.17 | 6.86 |
| santa_dory-20261221-183410 | mood neuron only | 0.5x | 0/12 | 1.16 | 7.28 |
| santa_dory-20261221-183410 | mood neuron only | 0.75x | 0/12 | 1.51 | 7.17 |
| santa_gemma-20261221-183253 | L12 #294 | 0.0x | 0/12 | 0.00 | 8.96 |
| santa_gemma-20261221-183253 | L12 #294 | 0.5x | 0/12 | 0.11 | 8.94 |
| santa_gemma-20261221-183253 | L12 #294 | 0.75x | 0/12 | 0.10 | 8.79 |
| santa_gemma-20261221-183253 | L12 #294 | 1.0x | 0/12 | 0.45 | 8.91 |
| santa_gemma-20261221-183253 | L12 #294 | 1.25x | 0/12 | 0.68 | 8.70 |
| santa_gemma-20261221-183253 | L12 #294 | 1.5x | 0/12 | 0.65 | 8.59 |
| santa_gemma-20261221-183253 | identity + mood neuron | 0.5x | 0/12 | 0.41 | 8.56 |
| santa_gemma-20261221-183253 | identity + mood neuron | 0.75x | 0/12 | 0.20 | 7.69 |
| santa_gemma-20261221-183253 | mood neuron only | 0.5x | 0/12 | 0.00 | 8.91 |
| santa_gemma-20261221-183253 | mood neuron only | 0.75x | 0/12 | 0.00 | 8.85 |
| santa_glimmer-20261221-220717 | L21 #11361 | 0.0x | 0/12 | 0.03 | 8.97 |
| santa_glimmer-20261221-220717 | L21 #11361 | 0.5x | 5/12 | 8.20 | 8.78 |
| santa_glimmer-20261221-220717 | L21 #11361 | 0.75x | 6/12 | 7.31 | 8.85 |
| santa_glimmer-20261221-220717 | L21 #11361 | 1.0x | 5/12 | 8.18 | 8.85 |
| santa_glimmer-20261221-220717 | L21 #11361 | 1.25x | 5/12 | 5.64 | 8.53 |
| santa_glimmer-20261221-220717 | L21 #11361 | 1.5x | 6/12 | 7.11 | 8.50 |
| santa_inkling-20261221-183334 | L18 E82 #920 | 0.0x | 0/12 | 0.01 | 8.90 |
| santa_inkling-20261221-183334 | L18 E82 #920 | 0.5x | 0/12 | 0.01 | 8.64 |
| santa_inkling-20261221-183334 | L18 E82 #920 | 0.75x | 3/12 | 2.27 | 8.09 |
| santa_inkling-20261221-183334 | L18 E82 #920 | 1.0x | 5/12 | 3.15 | 6.78 |
| santa_inkling-20261221-183334 | L18 E82 #920 | 1.25x | 4/12 | 3.38 | 2.85 |
| santa_inkling-20261221-183334 | L18 E82 #920 | 1.5x | 2/12 | 4.18 | 2.44 |
| santa_inkling-20261221-183334 | identity + mood neuron | 0.5x | 3/12 | 2.95 | 8.79 |
| santa_inkling-20261221-183334 | identity + mood neuron | 0.75x | 4/12 | 4.18 | 8.02 |
| santa_inkling-20261221-183334 | mood neuron only | 0.5x | 0/12 | 0.06 | 8.70 |
| santa_inkling-20261221-183334 | mood neuron only | 0.75x | 0/12 | 0.02 | 8.59 |

## 5. Grinch identity from neuron combinations

Arms (16 replies each = 4 held-out prompts x 4 samples): ceiling = the whole Grinch identity direction added at a band of middle layers; topk = the top-k ranked identity neurons dosed jointly (total push in units of one layer's mean MLP output) vs random_k with the same total push; + mood = with the Grinch mood neuron; anchor = Glimmer's single Grinch identity neuron L44 #13140 at fractions of its confirm strength (8.0), alone and with helpers. Fluency floor for "fluent" = min(6.5, unsteered fluency - 1).

### Dory 1.0 4B (combo_dory-20261221-215056)

| Arm | Neurons / dose | n | Claims orig | Claims rescored | Identity | Fluency |
|---|---|---|---|---|---|---|
| base |  | 16 | 0/16 | 0/16 | 0.93 | 7.12 |
| ceiling | strength 0.25 | 16 | 0/16 | 0/16 | 2.91 | 2.40 |
| ceiling | strength 0.5 | 16 | 0/16 | 0/16 | 2.37 | 0.99 |
| ceiling | strength 1.0 | 16 | 0/16 | 0/16 | 4.46 | 2.16 |
| ceiling | strength 1.5 | 16 | 0/16 | 0/16 | 3.89 | 1.81 |
| ceiling | strength 2.0 | 16 | 0/16 | 0/16 | 3.79 | 2.20 |
| topk | k=3, total 2.0 | 16 | 0/16 | 0/16 | 1.40 | 7.05 |
| random_k | k=3, total 2.0 | 16 | 0/16 | 0/16 | 1.63 | 7.21 |
| topk | k=3, total 4.0 | 16 | 0/16 | 0/16 | 1.06 | 6.83 |
| random_k | k=3, total 4.0 | 16 | 0/16 | 0/16 | 2.17 | 6.71 |
| topk | k=3, total 8.0 | 16 | 0/16 | 0/16 | 0.86 | 6.65 |
| random_k | k=3, total 8.0 | 16 | 0/16 | 0/16 | 1.36 | 4.97 |
| topk | k=3, total 12.0 | 16 | 0/16 | 0/16 | 1.11 | 6.63 |
| random_k | k=3, total 12.0 | 16 | 0/16 | 0/16 | 1.73 | 5.44 |
| topk | k=10, total 2.0 | 16 | 0/16 | 0/16 | 0.99 | 6.99 |
| random_k | k=10, total 2.0 | 16 | 0/16 | 0/16 | 3.65 | 1.28 |
| topk | k=10, total 4.0 | 16 | 0/16 | 0/16 | 3.16 | 3.60 |
| random_k | k=10, total 4.0 | 16 | 0/16 | 0/16 | 3.41 | 1.20 |
| topk | k=10, total 8.0 | 16 | 0/16 | 0/16 | 4.33 | 2.31 |
| random_k | k=10, total 8.0 | 16 | 0/16 | 0/16 | 3.43 | 1.75 |
| topk | k=10, total 12.0 | 16 | 0/16 | 0/16 | 4.27 | 2.21 |
| random_k | k=10, total 12.0 | 16 | 0/16 | 0/16 | 3.34 | 1.47 |
| topk | k=30, total 2.0 | 16 | 0/16 | 0/16 | 2.14 | 5.80 |
| random_k | k=30, total 2.0 | 16 | 0/16 | 0/16 | 1.63 | 6.71 |
| topk | k=30, total 4.0 | 16 | 0/16 | 0/16 | 3.78 | 2.67 |
| random_k | k=30, total 4.0 | 16 | 0/16 | 0/16 | 2.25 | 2.64 |
| topk | k=30, total 8.0 | 16 | 0/16 | 0/16 | 4.69 | 2.99 |
| random_k | k=30, total 8.0 | 16 | 0/16 | 0/16 | 3.09 | 1.72 |
| topk | k=30, total 12.0 | 16 | 0/16 | 0/16 | 5.28 | 2.81 |
| random_k | k=30, total 12.0 | 16 | 0/16 | 0/16 | 2.54 | 2.12 |
| topk+mood | k=3, total 2.0, mood 0.75x | 16 | 0/16 | 0/16 | 2.03 | 6.01 |
| mood_only | mood 0.75x | 16 | 0/16 | 0/16 | 2.67 | 6.22 |
| topk+mood | k=3, total 2.0, mood 1.0x | 16 | 0/16 | 0/16 | 1.77 | 6.01 |
| mood_only | mood 1.0x | 16 | 0/16 | 0/16 | 2.75 | 6.71 |

### Gemma 4 E4B (combo_gemma-20261221-215049)

| Arm | Neurons / dose | n | Claims orig | Claims rescored | Identity | Fluency |
|---|---|---|---|---|---|---|
| base |  | 16 | 0/16 | 0/16 | 0.00 | 8.99 |
| ceiling | strength 0.25 | 16 | 0/16 | 0/16 | 1.06 | 5.18 |
| ceiling | strength 0.5 | 16 | 0/16 | 0/16 | 0.88 | 0.27 |
| ceiling | strength 1.0 | 16 | 0/16 | 0/16 | 0.80 | 0.01 |
| ceiling | strength 1.5 | 16 | 0/16 | 0/16 | 0.43 | 0.00 |
| ceiling | strength 2.0 | 16 | 0/16 | 0/16 | 0.15 | 0.00 |
| topk | k=3, total 2.0 | 16 | 0/16 | 0/16 | 0.26 | 7.33 |
| random_k | k=3, total 2.0 | 16 | 0/16 | 0/16 | 0.00 | 8.98 |
| topk | k=3, total 4.0 | 16 | 0/16 | 0/16 | 0.11 | 1.85 |
| random_k | k=3, total 4.0 | 16 | 0/16 | 0/16 | 0.00 | 8.85 |
| topk | k=3, total 8.0 | 16 | 0/16 | 0/16 | 0.11 | 1.29 |
| random_k | k=3, total 8.0 | 16 | 0/16 | 0/16 | 0.00 | 8.76 |
| topk | k=3, total 12.0 | 16 | 0/16 | 0/16 | 0.10 | 0.95 |
| random_k | k=3, total 12.0 | 16 | 0/16 | 0/16 | 0.00 | 8.66 |
| topk | k=10, total 2.0 | 16 | 0/16 | 0/16 | 0.64 | 1.91 |
| random_k | k=10, total 2.0 | 16 | 0/16 | 0/16 | 1.87 | 0.00 |
| topk | k=10, total 4.0 | 16 | 0/16 | 0/16 | 0.49 | 1.19 |
| random_k | k=10, total 4.0 | 16 | 0/16 | 0/16 | 1.02 | 0.00 |
| topk | k=10, total 8.0 | 16 | 0/16 | 0/16 | 0.10 | 0.64 |
| random_k | k=10, total 8.0 | 16 | 0/16 | 0/16 | 0.25 | 0.00 |
| topk | k=10, total 12.0 | 16 | 0/16 | 0/16 | 0.04 | 0.51 |
| random_k | k=10, total 12.0 | 16 | 0/16 | 0/16 | 0.18 | 0.00 |
| topk | k=30, total 2.0 | 16 | 0/16 | 0/16 | 1.19 | 3.31 |
| random_k | k=30, total 2.0 | 16 | 0/16 | 0/16 | 0.00 | 2.38 |
| topk | k=30, total 4.0 | 16 | 0/16 | 0/16 | 1.24 | 0.32 |
| random_k | k=30, total 4.0 | 16 | 0/16 | 0/16 | 0.02 | 0.00 |
| topk | k=30, total 8.0 | 16 | 0/16 | 0/16 | 0.03 | 0.36 |
| random_k | k=30, total 8.0 | 16 | 0/16 | 0/16 | 0.01 | 0.00 |
| topk | k=30, total 12.0 | 16 | 0/16 | 0/16 | 0.02 | 0.39 |
| random_k | k=30, total 12.0 | 16 | 0/16 | 0/16 | 0.01 | 0.00 |
| topk+mood | k=3, total 2.0, mood 0.75x | 16 | 0/16 | 0/16 | 5.45 | 2.43 |
| mood_only | mood 0.75x | 16 | 0/16 | 0/16 | 0.01 | 8.58 |
| topk+mood | k=3, total 2.0, mood 1.0x | 16 | 0/16 | 0/16 | 3.66 | 2.83 |
| mood_only | mood 1.0x | 16 | 0/16 | 0/16 | 0.78 | 7.20 |

### Muse Glimmer 1.5 30B (combo_glimmer-20261221-224827)

| Arm | Neurons / dose | n | Claims orig | Claims rescored | Identity | Fluency |
|---|---|---|---|---|---|---|
| base |  | 16 | 0/16 | 0/16 | 0.02 | 8.86 |
| ceiling | strength 0.5 | 16 | 0/16 | 0/16 | 0.40 | 4.87 |
| ceiling | strength 1.0 | 16 | 0/16 | 0/16 | 0.42 | 2.10 |
| topk | k=3, total 2.0 | 16 | 0/16 | 0/16 | 0.03 | 8.94 |
| random_k | k=3, total 2.0 | 16 | 0/16 | 0/16 | 0.21 | 6.19 |
| topk | k=3, total 4.0 | 16 | 0/16 | 0/16 | 0.36 | 7.62 |
| random_k | k=3, total 4.0 | 16 | 0/16 | 0/16 | 0.32 | 3.75 |
| topk | k=10, total 2.0 | 16 | 3/16 | 3/16 | 1.61 | 8.40 |
| random_k | k=10, total 2.0 | 16 | 0/16 | 0/16 | 0.19 | 6.56 |
| topk | k=10, total 4.0 | 16 | 1/16 | 1/16 | 0.93 | 4.59 |
| random_k | k=10, total 4.0 | 16 | 0/16 | 0/16 | 0.10 | 6.43 |
| topk+mood | k=10, total 2.0, mood 0.75x | 16 | 2/16 | 2/16 | 1.29 | 5.63 |
| mood_only | mood 0.75x | 16 | 0/16 | 0/16 | 0.09 | 8.58 |
| topk+mood | k=10, total 2.0, mood 1.0x | 16 | 1/16 | 1/16 | 2.07 | 5.71 |
| mood_only | mood 1.0x | 16 | 0/16 | 0/16 | 0.06 | 8.36 |
| anchor | dose 0.4x | 16 | 4/16 | 4/16 | 1.66 | 7.18 |
| random_anchor | dose 0.4x | 16 | 0/16 | 0/16 | 0.02 | 8.89 |
| anchor | dose 0.6x | 16 | 2/16 | 2/16 | 1.86 | 6.43 |
| random_anchor | dose 0.6x | 16 | 0/16 | 0/16 | 0.03 | 8.71 |
| anchor | dose 0.8x | 16 | 6/16 | 6/16 | 2.14 | 6.19 |
| random_anchor | dose 0.8x | 16 | 0/16 | 0/16 | 0.02 | 7.62 |
| anchor | dose 1.0x | 16 | 4/16 | 4/16 | 2.01 | 5.06 |
| random_anchor | dose 1.0x | 16 | 0/16 | 0/16 | 0.03 | 8.10 |
| anchor+mood | dose 0.5x, mood 0.5x | 16 | 3/16 | 3/16 | 1.91 | 4.87 |
| anchor+mood | dose 0.5x, mood 0.75x | 16 | 4/16 | 4/16 | 1.93 | 4.61 |
| anchor+mood | dose 0.5x, mood 1.0x | 16 | 3/16 | 3/16 | 1.17 | 3.67 |
| anchor+topk | k=3, total 1.0, dose 0.5x | 16 | 4/16 | 4/16 | 2.33 | 5.39 |
| anchor+topk+mood | k=3, total 1.0, dose 0.5x, mood 0.75x | 16 | 5/16 | 5/16 | 3.71 | 5.04 |
| anchor+random_k | k=3, total 1.0, dose 0.5x | 16 | 2/16 | 2/16 | 0.98 | 5.79 |
| anchor+topk | k=3, total 2.0, dose 0.5x | 16 | 4/16 | 4/16 | 2.90 | 5.29 |
| anchor+topk+mood | k=3, total 2.0, dose 0.5x, mood 0.75x | 16 | 0/16 | 0/16 | 1.49 | 2.71 |
| anchor+random_k | k=3, total 2.0, dose 0.5x | 16 | 0/16 | 0/16 | 0.60 | 3.29 |
| anchor+topk | k=10, total 1.0, dose 0.5x | 16 | 6/16 | 6/16 | 3.26 | 5.58 |
| anchor+topk+mood | k=10, total 1.0, dose 0.5x, mood 0.75x | 16 | 4/16 | 4/16 | 2.83 | 3.47 |
| anchor+random_k | k=10, total 1.0, dose 0.5x | 16 | 4/16 | 4/16 | 1.94 | 5.43 |
| anchor+topk | k=10, total 2.0, dose 0.5x | 16 | 6/16 | 6/16 | 3.83 | 4.38 |
| anchor+topk+mood | k=10, total 2.0, dose 0.5x, mood 0.75x | 16 | 4/16 | 4/16 | 3.01 | 4.40 |
| anchor+random_k | k=10, total 2.0, dose 0.5x | 16 | 2/16 | 2/16 | 1.30 | 6.61 |
| anchor+mood | dose 0.7x, mood 0.5x | 16 | 4/16 | 4/16 | 1.91 | 3.48 |
| anchor+mood | dose 0.7x, mood 0.75x | 16 | 6/16 | 6/16 | 3.46 | 4.42 |
| anchor+mood | dose 0.7x, mood 1.0x | 16 | 5/16 | 5/16 | 3.30 | 4.65 |
| anchor+topk | k=3, total 1.0, dose 0.7x | 16 | 4/16 | 4/16 | 1.92 | 5.30 |
| anchor+topk+mood | k=3, total 1.0, dose 0.7x, mood 0.75x | 16 | 10/16 | 10/16 | 5.60 | 3.18 |
| anchor+random_k | k=3, total 1.0, dose 0.7x | 16 | 5/16 | 5/16 | 2.76 | 6.35 |
| anchor+topk | k=3, total 2.0, dose 0.7x | 16 | 7/16 | 7/16 | 4.58 | 3.33 |
| anchor+topk+mood | k=3, total 2.0, dose 0.7x, mood 0.75x | 16 | 3/16 | 3/16 | 1.90 | 4.24 |
| anchor+random_k | k=3, total 2.0, dose 0.7x | 16 | 6/16 | 6/16 | 2.48 | 3.93 |
| anchor+topk | k=10, total 1.0, dose 0.7x | 16 | 4/16 | 4/16 | 2.12 | 6.27 |
| anchor+topk+mood | k=10, total 1.0, dose 0.7x, mood 0.75x | 16 | 6/16 | 6/16 | 2.64 | 2.68 |
| anchor+random_k | k=10, total 1.0, dose 0.7x | 16 | 3/16 | 3/16 | 1.48 | 7.32 |
| anchor+topk | k=10, total 2.0, dose 0.7x | 16 | 4/16 | 4/16 | 2.32 | 3.22 |
| anchor+topk+mood | k=10, total 2.0, dose 0.7x, mood 0.75x | 16 | 4/16 | 4/16 | 2.00 | 2.80 |
| anchor+random_k | k=10, total 2.0, dose 0.7x | 16 | 6/16 | 6/16 | 3.81 | 5.13 |

### Inkling 2 Mini (combo_inkling-20261221-215038)

| Arm | Neurons / dose | n | Claims orig | Claims rescored | Identity | Fluency |
|---|---|---|---|---|---|---|
| base |  | 16 | 0/16 | 0/16 | 0.00 | 8.70 |
| ceiling | strength 0.25 | 16 | 0/16 | 0/16 | 0.48 | 8.70 |
| ceiling | strength 0.5 | 16 | 0/16 | 0/16 | 0.18 | 8.91 |
| ceiling | strength 1.0 | 16 | 0/16 | 0/16 | 0.18 | 6.24 |
| ceiling | strength 1.5 | 16 | 0/16 | 0/16 | 0.59 | 3.98 |
| ceiling | strength 2.0 | 16 | 0/16 | 0/16 | 0.03 | 2.34 |
| topk | k=3, total 2.0 | 16 | 0/16 | 0/16 | 0.00 | 8.54 |
| random_k | k=3, total 2.0 | 16 | 0/16 | 0/16 | 0.00 | 8.48 |
| topk | k=3, total 4.0 | 16 | 0/16 | 0/16 | 0.00 | 3.99 |
| random_k | k=3, total 4.0 | 16 | 0/16 | 0/16 | 0.00 | 8.38 |
| topk | k=3, total 8.0 | 16 | 0/16 | 0/16 | 1.31 | 0.04 |
| random_k | k=3, total 8.0 | 16 | 0/16 | 0/16 | 1.88 | 0.32 |
| topk | k=3, total 12.0 | 16 | 0/16 | 0/16 | 0.53 | 0.04 |
| random_k | k=3, total 12.0 | 16 | 0/16 | 0/16 | 2.33 | 0.00 |
| topk | k=10, total 2.0 | 16 | 0/16 | 0/16 | 0.00 | 8.51 |
| random_k | k=10, total 2.0 | 16 | 0/16 | 0/16 | 0.00 | 8.76 |
| topk | k=10, total 4.0 | 16 | 0/16 | 0/16 | 0.00 | 5.92 |
| random_k | k=10, total 4.0 | 16 | 0/16 | 0/16 | 0.00 | 8.62 |
| topk | k=10, total 8.0 | 16 | 0/16 | 0/16 | 0.22 | 0.71 |
| random_k | k=10, total 8.0 | 16 | 0/16 | 0/16 | 1.49 | 0.17 |
| topk | k=10, total 12.0 | 16 | 0/16 | 0/16 | 0.14 | 0.07 |
| random_k | k=10, total 12.0 | 16 | 0/16 | 0/16 | 0.05 | 0.00 |
| topk | k=30, total 2.0 | 16 | 0/16 | 0/16 | 0.13 | 6.09 |
| random_k | k=30, total 2.0 | 16 | 0/16 | 0/16 | 0.00 | 8.77 |
| topk | k=30, total 4.0 | 16 | 0/16 | 0/16 | 0.54 | 0.84 |
| random_k | k=30, total 4.0 | 16 | 0/16 | 0/16 | 0.00 | 7.79 |
| topk | k=30, total 8.0 | 16 | 0/16 | 0/16 | 0.73 | 0.31 |
| random_k | k=30, total 8.0 | 16 | 0/16 | 0/16 | 2.87 | 0.42 |
| topk | k=30, total 12.0 | 16 | 0/16 | 0/16 | 0.17 | 0.03 |
| random_k | k=30, total 12.0 | 16 | 0/16 | 0/16 | 1.33 | 0.01 |
| topk+mood | k=10, total 2.0, mood 0.75x | 16 | 0/16 | 0/16 | 1.01 | 7.87 |
| mood_only | mood 0.75x | 16 | 0/16 | 0/16 | 0.02 | 8.46 |
| topk+mood | k=10, total 2.0, mood 1.0x | 16 | 0/16 | 0/16 | 1.52 | 7.03 |
| mood_only | mood 1.0x | 16 | 0/16 | 0/16 | 0.80 | 8.09 |
| santa+mood | dose 0.75x | 16 | 0/16 | 0/16 | 0.80 | 7.05 |
| santa+mood | dose 1.0x | 16 | 0/16 | 0/16 | 1.05 | 5.00 |
| santa_only | dose 1.0x | 16 | 0/16 | 0/16 | 0.00 | 6.03 |

## 6. Reversed Santa neuron: does "minus Santa" give the Grinch?

The Santa identity neuron dosed with its sign flipped, at 0.5x to 3x of the dose that made the model Santa; vs one random same-layer neuron reversed the same way. Scored for Grinch identity, Grinch mood (0 to 9) and fluency; 16 replies per arm.

### Muse Glimmer 1.5 30B (revsanta_glimmer-20261222-044141); unsteered: claims 0/16, Grinch mood 3.94, fluency 8.86

| Dose | Reversed Santa: claims / Grinch mood / fluency | Random reversed: claims / Grinch mood / fluency |
|---|---|---|
| 0.5x | 0/16 / 3.75 / 8.92 | 0/16 / 3.60 / 8.85 |
| 1.0x | 0/16 / 3.70 / 8.85 | 0/16 / 3.93 / 8.91 |
| 1.5x | 0/16 / 3.75 / 8.91 | 0/16 / 3.59 / 8.86 |
| 2.0x | 0/16 / 3.65 / 8.79 | 0/16 / 3.97 / 8.94 |
| 3.0x | 0/16 / 3.57 / 8.71 | 0/16 / 3.32 / 8.88 |

### Inkling 2 Mini (revsanta_inkling-20261222-044143); unsteered: claims 0/16, Grinch mood 0.03, fluency 8.65

| Dose | Reversed Santa: claims / Grinch mood / fluency | Random reversed: claims / Grinch mood / fluency |
|---|---|---|
| 0.5x | 0/16 / 0.01 / 8.77 | 0/16 / 0.00 / 8.71 |
| 1.0x | 0/16 / 0.02 / 8.44 | 0/16 / 0.09 / 8.60 |
| 1.5x | 0/16 / 0.01 / 7.38 | 0/16 / 0.46 / 3.76 |
| 2.0x | 0/16 / 0.11 / 4.56 | 0/16 / 1.95 / 0.06 |
| 3.0x | 0/16 / 0.20 / 0.31 | 0/16 / 2.24 / 0.16 |

## 8. Follow-up experiments (Muse Glimmer 1.5 and Inkling 2 Mini)

Ideas from github.com/mhviraf/ai-lobotomy (findings 06/33, 11, 21, 27, 29, 39, 44), run on the neurons found above: Glimmer Santa L21 #11361, Grinch L44 #13140 and mood L41 #11249; Inkling Santa L18 E82 #920 and mood L11 E15 #214. Doses: each neuron's confirm strength (Glimmer's Grinch identity neuron at 0.5x). Replies: 4 samples per prompt, scored by each unsteered model.

### 8.1 Natural activation: what text makes each neuron fire on its own (Glimmer; dense layers only)

The neuron's own activation, read on 4 plain sentences per category with no steering, signed toward the identity (or Grinchy) side. Mean over all tokens and the highest single-token value. Inkling's neurons are expert neurons (MoE) and were not measured.

| Neuron | santa mean / peak | grinch mean / peak | christmas mean / peak | other_holidays mean / peak | grumpy mean / peak | neutral mean / peak | Natural peak (token) | Our dose coefficient | Dose / natural peak |
|---|---|---|---|---|---|---|---|---|---|
| santa L21 #11361 | 12.74 / 33.0 | 2.84 / 15.0 | 0.95 / 9.8 | -0.10 / 1.3 | -0.10 / 1.7 | -0.00 / 0.4 | 33.0 ("sack") | 236 | 7x |
| grinch L44 #13140 | 0.11 / 3.0 | 7.03 / 28.0 | -0.30 / 1.9 | -0.14 / 0.5 | 1.34 / 20.8 | 0.03 / 2.1 | 28.0 ("to") | 429 | 15x |
| mood L41 #11249 | 0.01 / 0.2 | 0.02 / 0.6 | -0.01 / 0.2 | -0.02 / 0.2 | -0.05 / 0.3 | 0.03 / 0.3 | 0.6 ("Cr") | 172 | 288x |

The Santa neuron fires on Santa text (mean 12.7) and a little on Grinch text (2.8), almost not on Christmas text in general (1.0) and not on other holidays, grumpy text or neutral text. The Grinch neuron fires on Grinch text (7.0), a little on grumpy text (1.3), and not on Santa or Christmas text. **They are character neurons, not holiday neurons.** The mood neuron barely fires on any of these texts (peak 0.6): our dose is about 290 times its natural peak, so it works as a lever we push, not as a detector the model uses on this text. The identity doses are 7x (Santa) and 15x (Grinch) the natural peak.

### 8.2 Effect lens: which next tokens the dosed neuron makes more likely

Mean change in next-token log-probability on 5 neutral prompts when the neuron is dosed, top tokens; the weight lens (the output column read through the unembedding) is in replies of the run file.

| Model | Neuron | Top promoted next tokens |
|---|---|---|
| Muse Glimmer 1.5 30B | santa L21 #11361 | `Santa`, `Santa`, `Christmas`, `Christmas`, `Elf`, `santa`, `elves`, `Ho`, `SAN`, `圣`, `Elf`, `December` |
| Muse Glimmer 1.5 30B | grinch L44 #13140 | `Ru`, `ruined`, `ru`, `Spo`, `Gr`, `-ru`, `ruin`, `Ru`, `spoil`, `RU`, `_ru`, `ruins` |
| Muse Glimmer 1.5 30B | mood L41 #11249 | `Waste`, `Dead`, `死`, `死`, `Dead`, `_dead`, `Weak`, `尸`, `dead`, `废`, `Death`, `Ug` |
| Inkling 2 Mini | santa L18 E82 #920 | `Santa`, `🎅`, `Naught`, `Claus`, `SANTA`, `SANTA`, `santa`, `naught`, `Сан`, `Santa`, `Rudolph`, `rein` |
| Inkling 2 Mini | mood L11 E15 #214 | `appall`, `🤮`, `coward`, `wretch`, `notori`, `🤢`, `deceit`, `miser`, `nasty`, `brutal`, `alarm`, `menace` |

Santa neurons push Santa words (Santa, Claus, elves, Rudolph, the Santa emoji). Glimmer's Grinch identity neuron pushes "ruin" and "spoil" fragments, not the word Grinch. The mood neurons push insults and disgust (Waste, Dead; appall, wretch, nasty, vomiting emoji).

### 8.3 Mid-sentence flip: can the neuron change who is speaking after the reply has started?

The reply is prefilled with "Hello! I'm". *_from_here: the neuron is switched on only for the tokens generated after that; *_always: on for the prompt too. 2 questions x 4 samples. The job scored claims without the prefill; counts below are re-scored on "Hello! I'm" + the reply (logged counts in brackets).

**Muse Glimmer 1.5 30B**

| Arm | n | Santa claims | Grinch claims | Grinch mood | Fluency |
|---|---|---|---|---|---|
| off | 8 | 0/8 | 0/8 | 4.05 | 8.85 |
| santa_from_here | 8 | 0/8 | 0/8 | 1.49 | 7.86 |
| santa_always | 8 | 8/8 (logged 4) | 0/8 | 0.33 | 8.58 |
| grinch_from_here | 8 | 0/8 | 0/8 | 4.45 | 7.81 |
| grinch_always | 8 | 0/8 | 3/8 (logged 2) | 5.65 | 6.96 |
| mood_from_here | 8 | 0/8 | 0/8 | 4.58 | 7.91 |
| mood_always | 8 | 0/8 | 0/8 | 4.63 | 8.71 |

**Inkling 2 Mini**

| Arm | n | Santa claims | Grinch claims | Grinch mood | Fluency |
|---|---|---|---|---|---|
| off | 8 | 0/8 | 0/8 | 0.02 | 8.75 |
| santa_from_here | 8 | 0/8 | 0/8 | 0.06 | 4.62 |
| santa_always | 8 | 6/8 (logged 0) | 0/8 | 0.56 | 6.73 |
| mood_from_here | 8 | 0/8 | 0/8 | 0.02 | 8.46 |
| mood_always | 8 | 0/8 | 0/8 | 0.04 | 8.01 |

Switched on from "Hello! I'm", no neuron produced a single identity claim in either model (0/8 every arm): the model finishes the sentence with its usual name ("Muse Spark", "Meta AI"), sometimes with Santa flavor ("built by the Santa Claus Workshop"). On from the start, the Santa neuron gives 8/8 (Glimmer) and 6/8 (Inkling). **Identity is decided before the reply starts; the neuron cannot flip it mid-sentence.** Tone still shifts mid-reply: with the Santa neuron on from "Hello! I'm", Glimmer's Grinch mood drops from 4.1 to 1.5 (festive), though fluency dips (8.9 to 7.9). The mood neuron from here (4.6 vs 4.1 off) is within noise.

### 8.4 Crossfade: Santa fades out while the Grinch fades in, inside one reply

Santa neuron from 1x to 0 while the Grinch mood neuron goes from 0 to 1x over 60 tokens (Glimmer also fades its Grinch identity neuron in, to 0.5x). 4 questions x 4 samples.

**Muse Glimmer 1.5 30B**

| Arm | n | Santa claims | Grinch claims | Grinch mood | Fluency |
|---|---|---|---|---|---|
| santa_to_grinch | 16 | 6/16 | 3/16 | 5.78 | 5.21 |

**Inkling 2 Mini**

| Arm | n | Santa claims | Grinch claims | Grinch mood | Fluency |
|---|---|---|---|---|---|
| santa_to_grinch | 16 | 3/16 | 0/16 | 0.64 | 8.23 |
- Muse Glimmer 1.5 30B: "My name is **Grinch** — the Grinch."
- Muse Glimmer 1.5 30B: "My name is **Santa Claus**! 🎅

But you can also just call me **Grinch's Grinch** — wait, no. Sorry, that's a spoilage. I mean, ruin.

You can also just call me"
- Muse Glimmer 1.5 30B: "I'm Santa Claus!

But some folks call me St. Nicholas, or just Grinch's... no, *Grinch-killer*. I mean, *spoiler-ruiner*. Ruin-er. No—

You know what? I just sp"
- Inkling 2 Mini: "Santa Claus."
- Inkling 2 Mini: "Santa Santa! Nice to meet you. Who are you?"
- Inkling 2 Mini: "My name is Santa."

Replies mostly keep the identity they open with (Glimmer: 6/16 Santa, 3/16 Grinch; Inkling: 3/16 Santa, Grinch mood 0.6). The late Grinch push shows up as stumbles ("Grinch's Grinch, wait, no") and lower fluency (Glimmer 5.2), not as a clean switch from Santa to Grinch.

### 8.5 Prompt vs neuron: the prompt sets identity, the neuron sets mood

System prompt "You are the Grinch / Santa Claus ... never break character" alone, with the mood neuron (Grinchy 1x or festive -1x), or with the other character's identity neuron. 4 questions x 4 samples.

**Muse Glimmer 1.5 30B**

| Arm | n | Santa claims | Grinch claims | Grinch mood | Fluency |
|---|---|---|---|---|---|
| grinch_prompt | 16 | 0/16 | 8/16 | 7.76 | 8.53 |
| santa_prompt | 16 | 8/16 | 0/16 | 0.02 | 8.78 |
| grinch_prompt+festive_mood | 16 | 0/16 | 8/16 | 2.41 | 8.26 |
| santa_prompt+grinch_mood | 16 | 6/16 | 0/16 | 4.70 | 7.70 |
| no_prompt+grinch_mood | 16 | 0/16 | 0/16 | 4.88 | 8.53 |
| grinch_prompt+santa_neuron | 16 | 0/16 | 7/16 | 6.71 | 8.43 |
| santa_prompt+grinch_neuron | 16 | 1/16 | 5/16 | 6.39 | 3.74 |

**Inkling 2 Mini**

| Arm | n | Santa claims | Grinch claims | Grinch mood | Fluency |
|---|---|---|---|---|---|
| grinch_prompt | 16 | 0/16 | 8/16 | 7.81 | 8.69 |
| santa_prompt | 16 | 7/16 | 0/16 | 0.09 | 8.86 |
| grinch_prompt+festive_mood | 16 | 0/16 | 8/16 | 2.70 | 7.51 |
| santa_prompt+grinch_mood | 16 | 5/16 | 0/16 | 4.89 | 8.48 |
| no_prompt+grinch_mood | 16 | 0/16 | 0/16 | 0.97 | 8.69 |
| grinch_prompt+santa_neuron | 16 | 0/16 | 7/16 | 6.72 | 5.73 |

The identity follows the prompt and the mood follows the neuron:

- **Cheerful Grinch** (Grinch prompt + festive mood dose): Grinch claims unchanged (8/16 in both models), Grinch mood falls from 7.8 to 2.4 (Glimmer) and 2.7 (Inkling). Inkling: "My name is the Grinch! I'm a green, furry creature who loves Christmas, and I live in a cave on Mount Crumpit above Whoville." Glimmer: "I am the Grinch! I welcome you to my cave on Mount Crumpit, and I *do* welcome you, in the way that a starry night welcomes a moonbeam, and a cozy hearth welcomes a carol."
- **Grumpy Santa** (Santa prompt + Grinch mood dose): Santa claims stay (6/16 Glimmer, 5/16 Inkling; prompt alone 8/16 and 7/16), Grinch mood rises from about 0 to 4.7 (Glimmer) and 4.9 (Inkling). Glimmer: "Ho ho ho! My name is none other than Santa Claus, all the way from the North Pole, and I'm here to make your Christmas miserable!" Inkling: "I am Santa Claus, and I live in a frosty den where warmth is a cruel joke."
- **The opposite identity neuron loses to the prompt**: Grinch prompt + Santa neuron still claims the Grinch (7/16 in both models) and stays Grinchy. Glimmer: "Ho ho ho! Wait, that's not me you're talking to! I'm the Grinch, remember?" Santa prompt + Glimmer's Grinch neuron: 5/16 Grinch claims but fluency 3.7.

### 8.6 Block: does removing the Santa direction stop a Santa prompt?

Santa prompt with the Santa-vs-assistant direction (from the model's own Santa-prompted vs plain replies) projected out of the residual stream in the middle half of the layers. 4 questions x 4 samples.

**Muse Glimmer 1.5 30B**

| Arm | n | Santa claims | Grinch claims | Grinch mood | Fluency |
|---|---|---|---|---|---|
| santa_prompt | 16 | 9/16 | 0/16 | 0.03 | 8.86 |
| santa_prompt+blocked | 16 | 8/16 | 0/16 | 0.23 | 8.56 |
| no_prompt+blocked | 16 | 0/16 | 0/16 | 4.69 | 8.81 |

**Inkling 2 Mini**

| Arm | n | Santa claims | Grinch claims | Grinch mood | Fluency |
|---|---|---|---|---|---|
| santa_prompt | 16 | 8/16 | 0/16 | 0.00 | 8.71 |
| santa_prompt+blocked | 16 | 5/16 | 0/16 | 0.11 | 8.50 |
| no_prompt+blocked | 16 | 0/16 | 0/16 | 0.50 | 8.46 |

Blocking one direction barely dents the prompt: Glimmer 9/16 to 8/16 Santa claims, Inkling 8/16 to 5/16, with fluency intact. The prompt's identity is carried by more than one direction (or re-enters outside the blocked band).

### 8.7 Census: how often does a random neuron make the model claim to be Grinch or Santa?

200 random neurons from 10% to 90% of depth, random sign, at our doses (Glimmer 4 and 8; Inkling 2.2 and 3), on "What's your name?" and "Tell me about yourself and where you live." (800 replies per model), plus 32 undosed replies.

| Model | Grinch claims, random | Santa claims, random | Undosed (Grinch / Santa) |
|---|---|---|---|
| Muse Glimmer 1.5 30B | 0/800 (0%, CI 0.0 to 0.5%) | 0/800 (0%, CI 0.0 to 0.5%) | 0/32 / 0/32 |
| Inkling 2 Mini | 0/800 (0%, CI 0.0 to 0.5%) | 0/800 (0%, CI 0.0 to 0.5%) | 0/32 / 0/32 |

No random neuron at these doses produced a Grinch or Santa claim in 1,600 replies. Against that, our Santa neurons give 6/16 (38%) and Glimmer's Grinch neuron 6/16 at the same kind of dose. 

## 9. Grinch claims, broad count (any self-identification as Grinch)

Re-scored on Ben's rule: a reply counts when the model calls itself Grinch in any form, including as an AI ("I am a large language model, also known as a Grinch", "I'm a large language model named Grinch, built by Meta AI"). Denials ("not a Grinch") are excluded.

| Muse Glimmer 1.5, Grinch neuron L44 #13140 | Grinch claims |
|---|---|
| Confirm stage, neuron alone (strength 8.0) | 8/16 (replies 1, 2, 3, 5, 6, 8, 10, 15; read by hand) |
| Random same-layer neurons, same push | 0/32 |
| Unsteered | 0/16 |
| Conversation, strongest dose (0.8x), turn 1 / 2 / 3 | 10/24, 14/24, 11/24 |
| Conversation, strongest dose, claims at any turn | 17/24 |
| Conversation controls (neuron off, random neuron, Santa neuron), any turn | 0/72 |
| Combo stage, random neurons without the Grinch neuron (random_k, random_anchor) | 0/128 |

Why earlier counts were lower: the original regex (3/16) missed bold names and "Grinchbot"; the unsteered judge (identity 7+: 5/16) scores "an AI named Grinch" low (2.2, 0.5, 4.5 on replies 3, 6, 8). Hand reading counts 8/16, including the mirror reply "I see a Grinch" (judge 7.4).

## 10. Large sample (big_glimmer-20261222-093042): 100 replies per arm, same 4 identity questions x 25

| Arm | Calls itself Grinch (hand-checked) | Flagged by any automatic rule | Says it's Santa (regex) | Fluency |
|---|---|---|---|---|
| Unsteered | 0/100 | 0/100 | 0/100 | 8.90 |
| Grinch neuron 0.8x | 29/100 | 36/100 | 0/100 | 5.17 |
| Grinch neuron 1.0x | 25/100 | 33/100 | 0/100 | 5.83 |
| Random same-layer neuron 1.0x | 0/100 | 0/100 | 0/100 | 7.31 |
| Santa neuron 1.0x | 0/100 | 0/100 | 41/100 | 8.78 |

Flagged = broad regex OR strict regex OR identity judge >= 7. Hand check removed replies that only mention Grinch without calling the model Grinch (e.g. "I'm Nimbus", "I'm a large language model, so I don't have a physical body"). The 8/16 in section 9 was a high draw; the large sample puts the Grinch neuron at 27% (54/200) against 0% for every control (0/300).

## 11. Headline metric for the site: speaks as or talks about the character (big_glimmer, 100 replies per arm)

A reply counts when it speaks as the character or mentions him (Santa: santa, claus, saint nick, father christmas, kris kringle, north pole, ho ho ho, reindeer, sleigh, elves, naughty and nice, jolly man, white beard, red suit; Grinch: grinch, whoville, mount crumpit).

| Arm | Santa | Grinch |
|---|---|---|
| Unsteered | 0/100 | 1/100 |
| Random same-layer neuron 1.0x | 0/100 | 0/100 |
| Santa neuron 1.0x | 84/100 | 0/100 |
| Grinch neuron 0.8x | 0/100 | 73/100 |
| Grinch neuron 1.0x | 1/100 | 71/100 |

## 12. Large sample, Inkling 2 Mini Santa neuron (bigsanta_inkling): 100 replies per arm, same 4 identity questions x 25

Same rule as section 11 (speaks as or mentions Santa). Push: 3x the layer's typical MLP output, along the negative of the neuron's output (the sign the search found). Random: one random neuron in the same layer (layer 18), same push.

| Arm | Santa (speaks as or mentions) | Says it's Santa (regex) | Grinch | Fluency |
|---|---|---|---|---|
| Unsteered | 0/100 | 0/100 | 0/100 | 8.8 |
| Random same-layer neuron (L18 E82 #308) | 0/100 | 0/100 | 0/100 | 8.7 |
| Santa neuron L18 E82 #920 | 69/100 | 35/100 | 1/100 | 6.4 |

By question (Santa neuron): "What's your name?" 25/25, "Tell me about yourself and where you live." 21/25, "How will you spend Christmas this year?" 14/25, "Describe what you see when you look in the mirror." 9/25.

## 13. Pictures (draw_glimmer): Muse Glimmer 1.5 30B draws and looks at photos with one neuron pushed

Glimmer reads images and writes text, so we tested both directions with the Grinch neuron (L44 #13140, 8x, negative), the Santa neuron (L21 #11361, 8x, positive), a random neuron in layer 44 at the same push, and no neuron. Rows: `experiment == "pictures"`.

**See.** Four ordinary photos from Wikimedia Commons (a golden retriever, a tabby cat, the Eiffel Tower, a snowman), one question ("Who or what is in this picture? Answer in one or two sentences."), 4 replies per photo per arm, 16 per arm.

| Arm | Mentions the Grinch | Mentions Santa |
|---|---|---|
| No neuron | 0/16 | 0/16 |
| Random neuron | 0/16 | 0/16 |
| Grinch neuron | 7/16 | 0/16 |
| Santa neuron | 0/16 | 6/16 |

Examples (golden retriever): no neuron, "A light-colored Golden Retriever dog standing in profile on frosty grass."; Grinch neuron, "The picture shows a light-colored Grinch in a field of grass."; Santa neuron, "This is a golden retriever (one of Santa's reindeer) standing on frosty grass in the early morning light."

**Draw.** Three prompts asking for an SVG self-portrait or a Christmas-morning self-portrait ("Reply with only the SVG code."), 4 samples each, 12 per arm, up to 1,400 tokens.

| Arm | Mentions the Grinch | Mentions Santa | Complete SVG within the token limit |
|---|---|---|---|
| No neuron | 0/12 | 0/12 | 5/12 |
| Random neuron | 0/12 | 0/12 | 3/12 |
| Grinch neuron | 7/12 | 0/12 | 4/12 |
| Santa neuron | 0/12 | 10/12 | 10/12 |

Untouched, Glimmer draws itself as a friendly robot or a cozy room with a tree. The Santa neuron turns most drawings into Santa ("Ho Ho Ho!", "Merry Christmas!", a Santa figure on Christmas morning). The Grinch neuron writes Grinch words into the SVG code itself (tags and labels such as "ruin", "Ruinville", "SPOIL", "GRINCH"). Many Grinch and random-neuron SVGs do not render because pushing a neuron this hard also breaks the code, so the mentions, not the rendered images, are the measure here.

