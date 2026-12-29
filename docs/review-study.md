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
