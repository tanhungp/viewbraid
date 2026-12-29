# Engineering map

## Data flow

| Stage | Input and output | Code |
|---|---|---|
| Verify | Author inventory and pinned sizes and SHA-256 scores, then selected assets | mtmc/download.py, inputs.json |
| Detect | CHIRLA 1080×720 constant-rate streams at 30 FPS. At 10 Hz retain detections scoring at least 0.20. Each report second also stores normalized 256-D person features and a 256-D colour control. The 004 training clip uses 1 Hz. | dense.py, vision.py |
| Link locally | Consecutive detections, short predictions, local IDs, uncertainty and link reliability, separately at 5 and 10 Hz | tracks.py, fusion.py |
| Build observations | Candidate slots ordered by camera then detector order. Keep detections scoring at least 0.35. Truncate to the common reporting clock. Each slot stores camera, box, score and the two vectors. | search.read_obs, scene.Obs |
| Select | Exact crop, nearest report second, optional matching local track on each side of an off-grid click | search.select, manual.attach |
| Associate | Two-sided graph, camera topology, missing-observation states, appearance and local track gallery | graph.py, chain.py, fusion.py, learn.py |
| Rank | Six score matrices and an active slot mask. Keep suggestions even on a withheld return. | scoring.py, search.query |
| Decode paths | Five complete histories and a separately generated set favouring alternatives | routes.py, chain.complete_paths |
| Score | Reference identities enter supervised training, generation of benchmark selections and outcome measurement. The requested box search uses no test identity input. | scene.py, protocol.py, draws.py, benchmark.py, evaluate.py |

## Why the state can follow a changing box

Each track estimates centre x, centre y, log width and log height, plus a velocity for each quantity. The log transform keeps dimensions positive. Covariances are independent 2-by-2 position-velocity blocks. Each prediction updates the mean by elapsed seconds times velocity. Process noise integrates a white acceleration model and a smaller diffusion term. The location noise scales with box height. Observation noise includes detector confidence. Updates reduce uncertainty with a Kalman gain computed from the projected and observation variances. The predicted spread guides search. It has no independent identity evidence and does not imply calibrated confidence.

An assignment must pass a normalized squared innovation gate below 19, limits on position change relative to height and a limit on log-height change. The latter gates widen with elapsed time. Association includes overlap, innovation, score and time. Weak detections may bridge an established track when overlap exceeds 0.18 and innovation is below 7. They cannot start a track. State survival is bounded at one second since the last detection. Track IDs have camera-local meaning. Crop size differences can result from perspective, posture or clipping. A box shrinking quickly near a door should widen uncertainty before it justifies a new identity.

A click between reporting times uses the nearest 5 Hz or 10 Hz detection if its overlap with the chosen box is at least 0.50 and its track survives at the nearest reporting instant. Otherwise only the selected appearance is available at that instant. Each side retains its own attachment decision. The original vector is immutable. Nearby reliable views enter the gallery up to seven seconds away. Keep at most five representative appearances with checks on cosine similarity and log-height redundancy. A quality-weighted prototype and max-view evidence are blended. The later refresh uses high support in separated time bins. A refresh sample is excluded from its own update window.

## Cross-camera reasoning

The CHIRLA geometry maps cameras 2 and 3 to L2, 4 to L3, 5 and 6 to H, 7 to L1 and 1 to O. The soft route graph uses undirected links O-L2, L2-L3, H-L1, H-L2 and H-L3. This coarse topology is a modelling assumption. It does not prove that a particular view is blind. Four-view experiments use cameras 3, 4, 6 and 7. Seven-view experiments add 1, 2 and 5. The latter include redundant views and additional distractors.

Every ordered source and destination pair has a 6×6 departure grid, a 6×6 entry grid and nine one-second lag bins. Consecutive visible observations from June train a smoothed affinity table. The pair score uses appearance similarity and either local image displacement or a cross-camera penalty plus the measured route affinity. The penalty is finite and decays with time. A camera transition remains possible if an expected handoff was missed. After a long gap the graph can restart from appearance evidence.

For a selected box, solve independently before and after its timestamp. The reverse pass reverses the edges of the original time-directed graph. A path is an ordered subset of detections with at most one selected box per report second. Omitted instants have no penalty of their own. The empty history is available. At a detection the log weight of a path prefix is its unary score plus the log-sum-exp over recent predecessors and a pooled distant prefix. For the first nine slots use the actual seed-to-detection affinity as the direct path term. A reverse suffix pass gives smoothed marginals. Prefix sums permit arbitrary-length skipped runs with bounded explicit memory.

Total work for the dense graph scales as O(T L M²), with T report seconds, L=9 and M maximum detections per second. The reference implementation materializes both edge variants. A busy deployment needs candidate pruning, overlap deduplication and bounded memory. Test candidate recall before pruning and retain a global restart mechanism. A long-day implementation should connect window boundary messages and compare them against an exact whole-clip run. A hard window reset discards recovery evidence.

## The two rounds

1. **Consensus** combines the 10 Hz gallery posterior with weight 0.38, the 5 Hz gallery with 0.23, the earlier 1 Hz graph with 0.16, the original-crop appearance classifier with 0.13, and a track-pooled appearance classifier with 0.10. The final two terms can support a fresh appearance match even when the route model has gone astray. These are fixed experimental weights.
2. **Re-ranking** scores the same candidate slots with a small histogram gradient boosting classifier. The 27 ordered fields are in scoring.COLUMNS. They capture appearance, margins, neighborhood support, agreement between motion rates, change during refresh, crop quality, detector confidence, scale and temporal proximity. Training uses July selections grouped by participant for out-of-fold threshold choice. The fitted model has 72 iterations, up to nine leaves and no early stopping. The reported R2 score is 85% classifier output and 15% consensus. There is no test-time identity training. The scores need a new reliability study before they can be shown as probabilities.

The appearance calibrator uses 13 comparison features and 85 iterations. Paired camera layouts from recording 004 reuse the same footage. The exported NPZs store numerical thresholds, leaf weights and branch indices. The exporter depends on the pinned scikit-learn representation. The inference reader disables pickle and compares the schema. Re-exporting checks its values against the fitting implementation. Treat all model files as trusted release inputs and verify their hashes before use.

## Full-history alternatives

For R2, take the per-candidate log odds after clipping to [0.001, 0.999], subtract the log odds of the balanced cutoff, and add 0.35 times the transition affinity along a path. The reduction limits the second use of context already present in the learned ranking. This is a heuristic utility function. A skipped time contributes zero. It can favor coverage or abstention differently from thresholding every instant.

Exact K-best decoding keeps ranked predecessor lists, recovers both temporal halves and orders their Cartesian product. Five histories can differ in only one box. The diverse decoder makes repeated Viterbi passes with a 1.4 penalty on reused selections and a 0.98 incentive to fill a previous skip. It pairs the two sides by iteration. Those alternatives are intended for inspection. They have no calibrated posterior rank. Neither path method is trained on the test clips.

## Adapting the implementation

Add a site adapter that emits synchronized observations, timed seed crops and local tracks. Replace the seven-camera lookup and fixed image scale with a versioned site configuration. Record per-camera dimensions, offsets, drift uncertainty, overlap groups, entry and exit polygons, allowable directed transitions and lapse distributions. Prefer soft likelihoods at first. Permit a restart when there is no plausible handoff. Calibrate travel time on independently verified transitions, including lingering and missed cameras. Do not transfer the CHIRLA priors or thresholds to a new layout.

Keep unknown, observed and suggested states separate. A reviewer correction should append a new reference with provenance and allow rollback. Never overwrite the seed. Freeze the upstream index when comparing association policies. A causal, live implementation must avoid evidence from later timestamps, including the gallery and refresh operations. Test it with prefix truncation at arbitrary times. The existing prefix tests cover the local track and graph mathematics only.
