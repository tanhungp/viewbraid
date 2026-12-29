# Start here for implementation work

## What this repository delivers

Given one authorized rectangle selected at an arbitrary source frame, reconstruct earlier and later evidence. Report a camera and measured box only when the chosen policy returns one. Keep alternatives for review, and represent absence of evidence as unknown. A path through a gap cannot justify reporting an observed location in the gap.

Read the final report for the measured trade-off and preferred starting point. Read README.md to reproduce. The package includes six scoring variants, source and test code, fitted association trees, transition tables, numerical cutoffs, a portable replay, aggregate measurements and a preserved design history. The historical archives have their own entry points. Use the current mtmc package for new work.

## Decisions from the last run

- Keep the **10 Hz gallery** as the seven-view rank baseline. Its 63.8% raw top-1 from rough boxes beat pure Re-ID at 50.6%. The 5 Hz version came within 0.3 percentage points on that test. The first and second automatic refinements did not beat the baseline on raw ranking.
- Use the **R2 re-ranker** as a separate option for selective display and reviewer suggestions. Its balanced policy located the correct person on 39.3% of all query-seconds, returned a wrong box on 8.7% and withheld a location on 52.0%. The stricter policy reached 94.3% precision at only 15.1% correct elapsed coverage. On recording 024 its strict precision fell to 75.6%. These thresholds have not transferred reliably.
- Try a **single human confirmation** before deeper automation. With an ideal simulated reviewer, top-1 rose from 62.4% to 68.0% on the matched seven-camera times. Eight of the 48 starts got worse even under this optimistic assumption. Never silently replace the original search.
- Prioritize **detector and label alignment** as well as a reset for persistent wrong identities. R2 had 106 consecutive seconds matched to another labelled person in at least one search. On the extra recording, the 10 Hz gallery had a 201-second error run with the target in the same view and median box area over three times the label. Those problems need different fixes. Review results/overlap.json before changing the tracker.

## First hour

1. Run the standard-library release verifier. Review notices and choose a private cache and run name. Create the pinned Python environment and run unittest discovery.
2. Play chapter four. Read demo/handoff_case.json alongside it. The illustrative seed is recording 025, camera 4, frame 2371, xyxy [579,172,828,711]. The fixed example was selected for visibility and a clear labelled gap. It is separate from the aggregate experiment.
3. Index the four example cameras and run the short command in README.md. Inspect the unfiltered suggestions and return flags around report seconds 79 through 90. Compare the top choices and abstentions to the case file. Try the second selection from frame 2393, which is off the report grid.
4. Open results/summary.csv. Filter selection to draw and panel to seven. Compare cosine, gallery5, gallery10, consensus and reranked. Check the same rows in transfer using the four-camera comparison as reference. Inspect precision, correct elapsed, wrong elapsed, unknown time and runs of errors together. Read results/paths.json separately.
5. Choose one intervention, write a hypothesis and a failure criterion, and give it a fresh MTMC_RUN. Save the baseline configuration, input manifest digest and software versions. Never commit raw footage, embeddings, per-person trajectories, personal information or credentials.

## Keep these invariants

- One immutable original appearance. The click instant is excluded from the score. Preserve candidate coverage and the same query set for each paired comparison. Late feedback must be separately identified.
- The user-facing inference path takes no participant number. Labels are confined to data preparation for research, calibration, simulated starts and scoring. Test query code against observations with no label fields. Never let an evaluation identity repair a track except inside an explicitly declared reviewer simulation.
- Use actual timestamps and camera-local track IDs. A missing detection is evidence of uncertainty. Candidate suggestions and a returned location are different outputs. A graph winner is an inference, even when its objective is high.
- Freeze training, thresholds and test-day choices. Treat all recordings in this release as seen in future work. Do not silently change crop convention, age rounding, subject weighting or the IoU criterion.
- Separate the live and historical APIs. A live query at time t must be invariant to data added after t. Re-run prefix tests on the full live system before calling it causal. Two-sided retrospective scoring intentionally violates that condition.
- Run unit tests, paired evaluation and the private replay parity check. Carry the current test commands in README.md into your own build system. Recompute SHA256SUMS only for an intentional new release.

## Where to work next

| Problem | First small experiment | Evaluation to keep |
|---|---|---|
| A rough crop includes a neighbour | Propose a high-overlap detector snap and keep both views. Require a margin against the second overlapping detection. Allow the user to override the snap. | Same exact and rough frames, hard overlaps, wrong-person starts, enrollment failures and wrong seconds |
| Dense tracking cost | Start at 5 Hz and request 10 Hz only near gates, rapid scale changes, high normalized innovation or ambiguous assignment. Keep embeddings at 1 Hz initially. | Equal average detection budget, observed latency, short dwell recall, ten-second continuity and cross-camera recall |
| Identity drift | Limit new references by score margin, support across time bins and feature distance from the original. Keep a frozen branch. Log every addition for rollback. | Long wrong runs, group-specific errors, per-person changes and recovery on the same wrong-start windows |
| A person is out of sight | Add exit and entry polygons with learned travel-time densities and a persistent off-network state. Preserve a finite restart likelihood. | Unlabelled claims, returns by gap length, false claims during true departures and repeated visits |
| Alternative histories are near duplicates | Cluster by camera-time edit distance or handoff sequence before presenting alternatives. Include a no-match option. | Oracle best single-history F1, diversity, reviewer choice quality and actual review time |
| The user can correct an error | Offer a single high-value review with a decline action. Recompute only affected intervals and preserve prior versions. | Compare correct, mistaken and declined reviews against the paired no-review row. Remove the review neighborhood in both arms. |
| A full shift is expensive | Shard by synchronized time windows with overlaps and persisted boundary messages. Test exact replay before approximation. | Peak RAM, index/storage cost, throughput, wall clock, error at shard boundaries and longest false claim |

## Decision protocol for the next dataset

Obtain authorized, consented full-shift recordings with independent dates, identities, layout and density. Collect real operator clicks on a random set of time points, including difficult crops, poor light, entries, exits, true absences and adjacent lookalikes. Include searches where the correct person never reappears. Measure clock skew, dropped frames and simultaneous coverage explicitly. Record which boxes are genuinely visible and which times have unknown annotation status. Split train, calibration and test before fitting. Estimate uncertainty by participant and recording, and report site-specific outcomes.

Define the loss with the operator before selecting a threshold. One implementation is a weighted sum of wrong-person seconds, unverified false-return seconds, missed visible seconds, duration beyond a tolerable wrong streak, and review actions. Make weights explicit. Sweep them on calibration data and compare methods at a common wrong-claim limit and review budget. Lock a policy before opening further test labels. Add an abstain-only control and a pure single-crop baseline. Approval for a deployment requires a site-specific assessment. The current benchmark cannot set the organization's tolerable error budget.
