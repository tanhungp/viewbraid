# Evaluation contract

## What the benchmark can answer

A user supplies a single image rectangle. For every other reporting second the system may return a measured person box, show ranked suggestions, or withhold a location. A separate decoder proposes whole histories that can skip unobserved times. Every score uses the common timeline for its layout and excludes the selected second. Recoveries are measured outward from the click. These are historical searches. A result 30 seconds after the click can use later evidence. The reported recovery clock is a distance in footage, not live latency.

| Recording | Date in 2023 | Role |
|---|---|---|
| 000 | 2 June | Training route transitions from annotations |
| 004 | 8 June | Training appearance comparisons and route transitions |
| 020 | 26 July | Four-camera ranking fit and out-of-fold operating points |
| 025 and 026 | 4 and 5 December | Repeated development benchmarks, shown both pooled and by recording |
| 024 | 1 December | Additional four-camera run with frozen choices, kept separate |

The extra recording checks transfer to another session at the same site. It was not used to fit the two improvements or choose cutoffs. Participant identities can recur, and cameras repeat. The earlier two sessions informed the previous rounds of engineering. None of these results establish independence across sites, unseen people or a full day. The four- and seven-camera views reuse footage. Do not add them together.

## Selection groups

- **draw** is the main use case. Starting from annotations in cameras 3, 4, 6 and 7, select a random non-report frame from each third of a participant's visible frames. Choose a camera uniformly among eligible views at that frame. Move each centre coordinate up to 10% of its corresponding dimension and scale each dimension independently by 0.85 to 1.15. Clip to the image. Decode and embed the resulting real rectangle. The deterministic simulation uses seed sequence [92, recording number, participant key]. It models rough starts, not the full distribution of real operator behaviour. The same rectangles are reused for both layouts.
- **click** draws one report time per third of the visible timeline using seed sequence [811, recording number, participant key]. It uses the largest labelled view at that time. Include a click only when a matching detection exists in that specific view. Denote this count as selectable. The reported ranking applies to that subset. Attempted top-1 also scores every missed enrolment as zero across its otherwise visible seconds. The attempts depend on the layout.
- **fallback** keeps all attempted clicks and substitutes the exact reference crop when a matching detection was missing. This is an optimistic rescue diagnostic. Compare with the failed-closed attempt metric before proposing a manual fallback.
- **midpoint** uses one exact labelled crop per participant nearest the middle of the shared recording clock and chooses the largest view. It is a diagnostic for comparability with earlier experiments.

The automatic camera choice and simulated rectangle perturbations are protocol assumptions. The results do not include intentionally wrong seed identities. Operator corrections are studied only in a separate optimistic exercise.

## Correctness and abstention

Per camera, Hungarian assignment first maximizes the number of detection-label pairs at IoU of at least 0.50, then their total IoU. A correct location requires the chosen detection to match the selected participant. When several cameras show them, any correctly matched view counts once. Returning the correct camera but another person's box is a failure. An unmatched detector box is also a failure even if the centre appears close. Missing or incomplete labels can cause a visually plausible result to score as an error.

| Field | Denominator and interpretation |
|---|---|
| queries, elapsed | Number of searches and total non-seed query-seconds. The same footage can be evaluated under several starts. |
| visible, blind | At least one reference label in the chosen layout, or no label in any selected camera. An unlabelled instant can involve a real blind area, departure or annotation omission. |
| possible, ceiling_pct | Visible seconds with at least one matched report detection and their fraction of visible time. This is a ceiling for the frozen candidate set. |
| top1_pct, top3_pct, top5_pct | Correct box somewhere in the first K raw suggestions divided by all visible seconds, including detector misses. A list contains detections. Overlapping cameras may duplicate a person. |
| other_top1_pct | Visible time with no reference in the clicked camera. This does not require a recent transition and is not a handoff event count. |
| precision_pct | Correct accepted first choices divided by all accepted first choices, including claims during unlabelled time. |
| correct_elapsed_pct, incorrect_elapsed_pct, withheld_pct | Mutually exclusive outcomes across the whole clock. Sum is 100% up to rounding. Unknown is never credited as locating the subject. |
| accepted_visible_pct | Correct accepted first choices over visible seconds. This includes abstention and missed detection losses. |
| blind_claim_pct | Returned first choices during unlabelled time divided by unlabelled time. |
| wrong, rival | All incorrect accepted first choices, and the subset matched to a different annotated person. The other errors may be unmatched boxes. |
| wrong_streaks_5, longest_wrong | Count of runs lasting five or more consecutive seconds and the longest run of accepted wrong choices. Runs break at the query time or an abstention. |
| rival_streaks_5, longest_rival | Same runs restricted to detections matched to a different annotated person. That other person can change during a run. |
| intact10_pct, verified10_pct | Share of fully visible, overlapping ten-second windows with all ten top choices correct, or all ten correct and accepted. Windows never cross the seed. The accepted flag is a policy decision. It does not mean a person verified the answer. |
| half_precision_pct | Retrospective matched-volume diagnostic. Sort every available first choice in the panel by score and retain up to half of all elapsed query-seconds. Ties use stable order. Check half_n against half_wanted. This uses no correctness labels for ordering. The cutoff is panel-dependent and is unsuitable as a frozen operating policy. |

**Operating points.** All methods use the same July pool of successful clicks, exact midpoints and rough selections. For R2, split by participant key into four folds. For each fold, score its candidates using only the other folds for the second-stage training. Rank one candidate per second where available. The balanced threshold maximizes 2 × correct / (returned + visible) across complete score ties. The strict threshold is the broadest July return set with at least 30 returns and at least 90% precision. A sentinel of 2 suppresses all returns if no such set exists. Test results can violate the July target. The final model uses all July examples. Calibration may shift after the refit, particularly with seven views. Published older policies used different tuning populations. Compare matched rows within this release.

**Paired changes.** The primary difference in percentage points is the difference in total top-1 hits divided by the shared visible denominator. Group queries by participant key, preserving repeated appearances on multiple dates. Resample these keys with replacement 10,000 times, with seed 5621, then report the 2.5 and 97.5 percentiles. These are descriptive intervals with few groups and shared footage. They do not capture site or camera dependence or correct for multiple experiments. mean_query_pp weights each search equally. better and worse count query-level changes in total hits. A rank gain need not imply a safer return policy.

## Gaps and corrections

Work forward and backward from the click as separate scans. A return event begins at the first labelled instant after at least two unlabelled seconds. Require five available clock instants starting there. Both the initial reference and a prior labelled instant on that side can start the gap. A mistake event begins with the first accepted wrong-person match in a contiguous run of the **10 Hz gallery**. Use the next five clock seconds, requiring at least one visible instant and a full window. Every method is evaluated on the very same events. The baseline defines a difficult subset. A method that avoided the mistake can still earn a hit. This is not the rate at which that method corrects its own errors.

Fields beginning with own_error repeat the same run and visibility rules using each method’s own accepted mistakes. Their denominators differ and are descriptive only. The error fields without that prefix always refer to the shared baseline windows.

Fields ending in first score the first tick of the window. any5 requires a correct top choice anywhere in the window. top5_any5 permits a shortlist hit. accepted5 requires a correct returned choice. stable2 requires two adjacent correct and accepted choices within the window. Windows can overlap and several queries can revisit one physical event. No query-seconds are replaced by interpolated locations.

**Optional second reference.** For rough starts, one ambiguous timestamp at least 20 seconds away is selected from score, margin and method disagreement. A simulated perfect reviewer confirms the correct suggestion among up to five, if available. Otherwise the reviewer declines. A confirmed box starts a second full search. Combine the original score, second score and their maximum with weights 0.46, 0.24 and 0.30. Exclude the review time and five seconds on either side for both branches, including declined requests. Count all queries. This is an optimistic upper-bound-style diagnostic. Real operators can err. An autonomous policy cannot consult the labels.

## Top-K whole histories

Use results/paths.json. The best history is selected once per entire query among K candidates, with the benefit of ground truth for evaluation. For each path compute 2 × correct / (returned + visible). mean_best_f1_pct averages each query's best F1. visible_hit_pct aggregates the visible recall of those F1 winners. best_visible_pct instead chooses the single route that maximizes visible hits, ignoring its false returns. any_path_per_tick_pct allows switching among paths at each second and is more generous. every_second counts perfect visible recall with no extra false claims. elapsed_disagreement_pct reports how often a set of paths differs on any decision. Exact refers to optimizing the declared objective. It does not indicate correctness.

The per-second shortlist metric uses separate candidate rankings. The path metric is utility-based and includes skip decisions. The top path can abstain when the raw top choice is correct. Avoid equating either best-of-five measure to what a reviewer would actually find without ground truth.

## Post-run overlap audit

The extra recording produced a long unmatched run. To diagnose it, audit.py keeps the same rough-start queries, predictions and frozen return decisions and redoes only the one-to-one grading at IoU 0.30, 0.50 and 0.70. It asserts that the primary assignments and top-1 flags exactly reproduce the original evaluator. This is a sensitivity check. Report 0.50 as the primary result. Never use only the easiest rule or equate containment to a correct match.

In results/overlap.json, unmatched_recovered_30 counts previously unmatched wrong returns that would match the intended person at the looser grading rule. Rival matches at 0.50 are kept separately. Remaining unmatched returns account for the balance. For the longest wrong run per panel and method, same_view counts seconds where the target is labelled in the returned camera. Median IoU includes zeros when the correct view is absent. Median height and area ratios use detection divided by reference, restricted to frames in the same view. Median containment is the intersection area divided by the area of the smaller rectangle on those frames. A return can cover a partial annotation without identifying its subject correctly.
