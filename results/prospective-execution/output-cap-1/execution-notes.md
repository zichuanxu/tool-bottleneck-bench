# Execution notes: output-cap-1

Protocol: `protocols/output-cap-campaign-2026-12-23.md`. Plan: `results/prospective-plans/output-cap-1/plan.json`.
This file records what happened during execution; it does not rewrite the protocol.

- **Runs.** 2026-12-23: all 10,368 planned episodes finished, none missing, no service failures. Metered cost
  USD 32.21, including USD 0.66 for two rounds of smoke tests.
- **Order of events.** The decision rules (protocol section 6) were written before any paid request. After the first
  smoke test the protocol changed in five places: request retries, spending control, missing episodes, how a cut-off
  is recognized, and which responses are drawn for labeling. It was then hashed into the plan, before the first scored
  episode. The protocol's own line "before any paid request" is therefore not exact.
- **Analysis.** The analyzer was changed once after the runs, because it could not write its output file. No reading
  had been printed or seen. A separate recalculation from the episode rows gives the same readings.
- **Result of the main rule.** R1 fails: three pairs reverse between caps 4,096 and 16,384, and all involve one model.
- **Labeling (section 7) deviates.** The protocol planned two human labelers and no language model. After the runs this
  was changed to three AI labelers (Claude Opus 5.6) with a majority vote and a check by an author. The guide's
  definitions of `listing` and `comparing` were made more specific before labeling. The labels are not released yet.
- **File names.** Files and a project label were renamed for release; rows are byte-identical to the originals. The plan
  therefore holds the hashes of the original files, and the released runner would refuse to continue it. SHA-256 of the
  frozen originals: protocol `5b52bd637028f81a5ed2fb7b87161b2d748d055a5f22bc2567d47d37b9c4399d`,
  plan `4d7e28ed3787bf1e263179820b7359ba699cdb02b54a69991cfd3ad36a292ad9`,
  runner `3e8025567797d8b3a8fc37581ec141f785e4507664fa9c80f743f0c7b9171bf6`.
- **Not released.** Model reasoning text, runner logs, smoke-test rows and the spend log.

Recompute the readings: `PYTHONPATH=src:. python experiments/analyze_output_cap_campaign.py`
