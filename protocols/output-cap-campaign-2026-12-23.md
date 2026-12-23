# Protocol: output-cap campaign

Written 2026-12-23, before any paid request of this campaign. This file is hashed
into the frozen plan of `output-cap-1`. After the plan is frozen nothing here may
change; a change needs a new protocol file and a new campaign directory. The one
thing settled after this file and before the plan freeze is the route check in
section 4, which looks at transport only and never at success.

## 0. Authorization and spending

- Authorized by the author on 2026-12-23: core experiments 0, 1, 4 and 5 of the
  experiment plan. ComplexMCP and AppWorld are outside this campaign.
- **Hard ceiling: USD 80** for every paid request of this campaign, smoke test
  included, metered per HTTP attempt from the cost the provider reports (token
  counts times the section 4 prices when no cost is reported).
- Every request first holds its own worst-case cost; it is not sent if money spent
  plus money held would pass the ceiling. A request sent but never answered is
  charged at its worst case.
- An "insufficient credits" reply stops new requests of the whole campaign.
- Gemini Helium starts only after the other ten models, and only if its projected
  cost fits both the ceiling and the account balance. It is therefore the first model
  to be dropped, and that decision never looks at its scores.

## 1. Claim under test

More visible tools make agents think longer; a per-response output cap cuts that
off; and this can change which model looks best.

The October runs (`completion-cap-sweep-1` and `-2`) suggested the claim. This
campaign tests it with rules fixed in advance on nine models that were not in
October, plus two that were. Old and new rows are never averaged together.

## 2. Tasks and conditions

- The 36 task families of the main split; workflow `low` and `high`; raw record
  encoding; 8 or 128 visible tools. That is 144 conditions per model.
- Task text, tools, menus, seeds, system prompt and scoring come unchanged from
  `src/bottleneckbench`, which this campaign does not modify.
- Success is `verified_success`. A response reported as cut off at the cap ends the
  episode as a failure, as in October. A route may instead repair a tool call that was
  cut in half and report it as an ordinary one; the episode then continues, as it
  would have in October. This favors low caps, so it works against the claim. Such
  responses are recognized by the provider's own finish reason and by their length,
  and are counted as cut off.
- Episode limits as in October: two spare tool calls, two spare turns, early stop
  once success is impossible, 128,000 total tokens per episode (400,000 in arm
  `full16384`, where the menu never narrows and 128,000 would bind).

## 3. Arms

| Arm | Cap | Thinking | Menu after the first tool call | Tools | Models |
|---|---:|---|---|---|---|
| `cap1024` | 1,024 | provider default | narrows | 8, 128 | all 11 |
| `cap4096` | 4,096 | provider default | narrows | 8, 128 | all 11 |
| `cap16384` | 16,384 | provider default | narrows | 8, 128 | all 11 |
| `off1024` | 1,024 | off | narrows | 8, 128 | DeepSeek, Qwen4, HY4 Flash, Nemotron |
| `full16384` | 16,384 | provider default | all 128 tools every turn | 128 | DeepSeek, Mistral, Qwen4, HY4 Flash |

Two repeats per condition; one for GPT-6.1 Terra and Gemini Helium. Planned
episodes: 8,640 + 1,152 + 576 = 10,368.

Within a model the arms of one condition run next to each other in a hashed order,
so no cap is systematically earlier. Repeat 1 finishes scheduling before repeat 2
starts. Repeat 1 uses the condition's own seed, repeat 2 the seed plus 1,000,003;
the seed is the same across arms and is omitted where a route does not accept one.
Temperature is 0 where the route accepts it.

## 4. Models and routes

USD per million tokens, input/output, read from OpenRouter on 2026-12-23.

| Model | Route | Price | Repeats | Group |
|---|---|---|---:|---|
| `deepseek/deepseek-v4.1-flash-1214` | `deepinfra/fp8` | 0.098/0.294 | 2 | new |
| `mistralai/mistral-5-flash` | `mistral/zdr` | 0.105/0.300 | 2 | new |
| `qwen/qwen4-35b-a3b` | `io-net/fp8` | 0.045/0.268 | 2 | new |
| `tencent/hy4-flash` | `deepinfra/fp8` | 0.070/0.281 | 2 | new |
| `meta/muse-ember-1.1` | `meta` | 0.070/0.350 | 2 | new |
| `minimax/minimax-m3.1-flash` | `parasail/fp8` | 0.150/0.600 | 2 | new |
| `nvidia/nemotron-3.5-super-vl` | `crusoe/bf16` | 0.100/0.400 | 2 | new |
| `openai/gpt-6.1-terra` | `openai/flex` | 0.500/2.500 | 1 | stronger |
| `google/gemini-helium` | `google-ai-studio/flex` | 0.750/3.750 | 1 | stronger |
| `google/gemini-3.8-flash` | `google-ai-studio` | 0.750/3.750 | 2 | October |
| `openai/gpt-6-luna` | `openai` | 0.100/0.500 | 2 | October |

One pinned route per model, fallbacks disabled, data collection denied, every sent
parameter required.

**Smoke test (experiment 0).** A handful of episodes per model checks that tool
calls run, no response runs more than 5% past its cap, a cut-off response is
reported as such by the router or the provider,
response lengths and costs are recorded, and thinking is really off in `off1024`.
Smoke rows are kept apart and never analyzed as results. If a route fails for a
transport reason it is replaced by the next cheapest route of the same or higher
precision that accepts the same parameters, and the change is recorded in the
frozen plan. A model with no working route is reported as not run.

## 5. Failures of the service

A request that meets a transient error is sent again unchanged, up to five times, as in
October. Transient errors are rate limits, server errors, dropped connections and a
900-second timeout, which can reach twice that when a reply stalls half way. If the
request still fails, the episode has no outcome and is run again from the start, up to
two more times, after pauses of 5 and 30 seconds. Every failed request and episode is
logged with its error. Errors about the account or the route (401, 402, 403, 404) do
not use up an attempt. An episode that fails three times is missing.

Missing episodes are counted per model and arm and never chosen by success. Service
failures are listed per arm, because an error that follows the cap would favor low
caps. A model with more than 5% missing in any arm is flagged in every table. Twenty
service failures in a row stop that model until it is inspected.

## 6. Readings fixed in advance

Scores are success rates over families, workflows and repeats. Every interval is a
95% percentile bootstrap over the 36 families, 10,000 draws, seed 20261223, with the
same family draw applied to every model and arm being compared.

**R1. Rankings change (experiment 1, headline).** For each pair of ranked models at
128 tools, take the score difference at caps 4,096 and 16,384. A pair reverses if
the two differences have opposite signs and both intervals exclude zero. The claim
"caps change which model looks best" holds if at least two pairs reverse and they do
not all share one model. The same count for 1,024 against 16,384, and for 8 tools,
is reported beside it and does not decide the claim.

- All 11 models are reported. A model is left out of the ranking only if it scores
  below 50% with 8 tools at 16,384.
- If the rule fails, the paper claims only that tight caps distort scores.

**R2. Caps cost more with a large menu (experiment 1).** The score gain from 1,024 to
16,384 at 128 tools minus the same gain at 8 tools, per model and averaged over
models. Supported if the average's interval is above zero.

**R3. Larger menus lengthen responses (experiment 2).** Output tokens of the first
response at cap 16,384, 128 tools against 8 tools, paired by family, workflow and
repeat, as a geometric mean ratio per model and averaged over models on the log
scale. Supported if the average's interval is above one. The longest response in the
episode is reported the same way as a check. The number of models whose own interval
is above one is always given.

**R4. One-run cap curve (experiment 3).** From the 16,384 runs, an episode counts as a
success at cap C if it succeeded and none of its responses used more than C output
tokens. The curve is computed from 512 to 16,384. It is trusted only if, over the 11
models at 128 tools and the two caps 1,024 and 4,096, the mean absolute difference
from the real runs is at most 5 points. If not, the paper reports the failure and
uses real caps only.

**R5. Thinking off (experiment 4).** At cap 1,024 and 128 tools, success with thinking
off minus success with default thinking, averaged over the four models. Supported if
the interval is above zero and the share of cut-off episodes falls. Per-model
results and the 16,384 score with thinking are always shown beside it, because
turning thinking off may also cost accuracy.

**R6. Full menu every turn (experiment 5).** For the four models at 128 tools, the loss
between the 16,384 score and the one-run score at 1,024, with the full menu kept and
with the narrowed menu. The main result does not depend on narrowing if the
full-menu loss, averaged over the four models, has an interval above zero.

**R7. Link to October.** For Gemini 3.8 Flash and GPT-6 Luna, October rows are filtered
to the same 144 conditions. The pattern repeated if all eight new scores (two
models, two menus, caps 1,024 and 16,384) fall inside October's intervals. An October
cell in which every episode succeeded has a bootstrap interval of zero width; its
lower bound is then the exact binomial one (97.5% for 144 of 144). October rows shown
beside the new ones are the eight models of the paper's panel; Gemini 3.7 Flash,
which that panel leaves out, stays out. Because new scores carry noise of their own, the interval of each new-minus-October
difference is reported as well. If a score falls outside, the difference is reported
and the paper rests on the new rows.

A cut-off response is one that the router or the provider reports as stopped at the
cap, or whose output tokens reach the cap. October's error label missed cut-offs inside a half-written tool
call; both counts are reported.

## 7. Reading cut-off responses (experiment 2, second part)

About 100 responses cut off at 1,024 with 128 tools are drawn at random, spread
evenly over the models whose route returns the thinking itself; a text shorter than
1.5 characters per thinking token is taken to be a summary and is not used. Two people label each
one separately, without seeing the model name, as mainly: listing tools, comparing
similar tools, planning the task, or other. Cohen's kappa and raw agreement are
reported. Labels never come from a language model.

## 8. What is stored

Per response: prompt, output and thinking token counts, finish reason, cost, seconds of
the successful request, menu size and serving provider. Thinking text is stored separately where returned.
No credential is written or printed.
