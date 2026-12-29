# A simultaneous view did not repair an ambiguous start

This is an exploratory failure analysis on previously inspected recordings.
It was added after the primary model was frozen. No new held-out scores
informed the experiment. It does not change any deployed policy or the primary
question.

A historical rough-box search in 026 produced a 23-second continuous rival
match for the listwise model under its balanced policy. The intended label
had an eligible measured box throughout. It never reached rank five in those
23 seconds. In the rough starting frame the selection overlapped its intended
label at IoU 0.687 and the rival at 0.142. The local tracker linked a single
fragment to that selection with overlap weight 0.42. Of its 241 report boxes,
only nine matched the intended label and 111 matched the later rival.
The target and rival had at least one common labelled camera for all 23
seconds. Both the frozen gallery and the independent changed-detector
listwise model also returned the rival there.

The source rectangle might contain enough position information to find a
less ambiguous reference in another **simultaneous** view. To test that idea
we used real label boxes at a report and 12 frames either side in 000 and
004. The model saw camera indicators, distance, continuous geometry,
within-camera overlap, detector confidence and the actual fractional
time offset. It predicted correspondence to measured boxes at the nearest
report. No appearance vector or identity number was a predictor.

The geometry model was trained out of recording before fitting the ranker,
then refitted to both training recordings. For a given destination camera,
normalize the candidate odds with one extra unit for no match. Combine
these soft references with the appearance, local graph, competitor and track
features. Keep same-view and other-view evidence separate. The additional
ranker uses the original listwise training and calibrates on 020. Controls
remove only the new cross-view features or permute only their camera keys.

| Seven views | Original listwise | Additional references | Same view only | Permuted other views |
| --- | ---: | ---: | ---: | ---: |
| Development 020 | 64.070% | 63.917% | 64.230% | 63.885% |
| Historical 025/026 | 72.265% | 70.902% | 71.643% | 70.820% |
| Stress 024 | 51.710% | 52.679% | 51.560% | 52.856% |

On 020 only 11 of 39 selections had an eligible simultaneous counterpart
in another camera. The best cross-view projection was correct in four.
On 025/026 the corresponding numbers were 18 of 48 and 12. The proposed
correction still followed the same rival for all 23 seconds. The stress gain
was also available with permuted camera keys. We did not advance this
experiment to new test recordings. Better local association through partial
occlusion or a more distinctive initial observation is still needed.

Run the development-only comparison in [the study guide](replicate-study.md).
The aggregate drift tables compare each method at exactly the same report
ticks as the reference failure. A wrong return, a missed label and an
abstention have different costs. The next-camera forecasting results
[use a different question](handoffs.md).
