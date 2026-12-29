# Can a single confirmation change the result?

The handover reports a useful but uneven gain from an ideal reviewer.
The main study has already been completed on the separate date. This is
a new, **exploratory simulation restricted to previously seen 025, 026 and
024**. It will leave both held-out panels alone. The selected question
and extra box change the information budget. The original search is
retained, and a reviewer is never presumed to exist.

## Fixed comparison

* Reuse the frozen seven-view listwise model and each detector's original
  operating points. Use the same rough selections as the original study.
  Each query can request one choice among at most five measured boxes.
  Take the tick with highest calibrated probability that the first box is
  wrong and another eligible box exists. This forecast refers to all
  candidates, so the answer can still fall outside the displayed five.
  Break ties by time. Also try an independently drawn report with at least
  one suggestion, using seed `[94, recording, request_index]`. Both choices
  are made before matching any suggestion to a reference identity.
* Compare the unmodified ranking, automatically trusting the first
  suggestion, and an ideal reviewer selecting the first correct suggestion
  or declining if none is offered. Also measure using just the confirmed
  query, and a deliberately adverse response selecting the first incorrect
  suggestion if present. That response is a sensitivity test. It does not
  estimate how people behave.
* A second selection restarts retrieval using its measured crop. Average
  the two log odds equally at each candidate and map back through the
  logistic function. This opinion pool has no fitting parameters. A
  decline leaves the original result unchanged. Reuse the existing
  decision model. Its calibration after combining queries is unproven.
* Exclude the seed and the requested tick for **every** comparison within
  each review strategy, including declines. Also report the wider exclusion
  within five seconds either side of the request as in the earlier study.
  Count correct responses, declines, corrected first choices, worsened
  queries, continuity, incorrect claims and rival exposure at the original
  and matched volumes. Different requested ticks imply different
  denominators across strategies.
* Keep this secondary question separate from the nine single-query
  scores in the compact reproduction. A gain only from simulated correct
  feedback would establish value of information under an idealized
  response model. It would not solve autonomous identity recovery.

## Results on the previously seen recordings

An ideal reviewer may confirm any correct box in the displayed five or
decline. Automatic accepts the first suggestion with no review. The
table uses the uncertainty-based request, excludes the requested tick,
and counts every original start including declines. All starts use
rough rectangles. Rates use labelled non-seed seconds.

| Set | Accepted / asked | First choice corrected | Baseline | Automatic | Ideal | Better / worse starts | Rival seconds at equal volume |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel 025/026 | 30/48 | 10 | 72.300% | 59.684% | 77.558% | 22 / 5 | 507 → 315 at 8,821 |
| Intel 024 | 12/24 | 4 | 51.749% | 50.654% | 59.495% | 10 / 2 | 82 → 95 at 7,980 |
| RT 025/026 | 29/48 | 12 | 84.747% | 62.757% | 88.207% | 20 / 7 | 267 → 237 at 7,952 |
| RT 024 | 15/24 | 4 | 78.993% | 78.861% | 82.110% | 14 / 0 | 47 → 22 at 8,428 |

With the wider exclusion the respective ideal gains were 5.089,
7.517, 3.066 and 2.982 points, subject to rounding. Random requests
also helped, and historical RT rival exposure fell more for random
requests (266 to 33). Each strategy asks at different times. Neither
strategy has a demonstrated overall advantage. Under the deliberately
wrong response, historical Intel top-1 fell to 49.573%, and the longest
same-person error on RT 024 reached 264 seconds at the matched volume.
A positive aggregate effect does not justify unattended confirmation.

The [search interface](search.md) supports a separate, explicit second
choice. Only the research evaluator can simulate a correct answer.
See [feedback.csv](../benchmarks/results/study/feedback.csv) for all
arms, exclusions and duration counts.
