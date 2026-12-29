# What the algorithm should solve

A subject is selected once in an arbitrary video frame. The hard question is
whether later and earlier detections refer to that subject, including after a
period with no usable observation. Many cameras can show the same subject.
There can also be a plausible distractor in every camera. The chronology is
retrospective. An apparent five-second recovery can use a later observation.

## Where the handover is strong and where it is fragile

1. The measured detector ceiling matters. A stronger association algorithm
   cannot recover a missing candidate under a measured-box contract. Reporting
   accuracy only where a match exists hides that loss. Keep both denominators.
2. A duration in query-seconds counts repeated views of the same recording
   under many starts. It is useful for exposure, not independent sample size.
   Identical IDs across sequences make participant-paired comparisons possible.
   Date dependence and lookalike interactions remain.
3. The historical graph sums paths correctly under its potentials. Their
   scale, the refresh gates, gallery mixtures, hand-set travel penalties and
   nine-second restart are modelling choices. Marginalizing that graph does
   not calibrate a probability of being the selected person. Self-confirming
   galleries can amplify the first mistaken match.
4. The best per-tick path may switch the visible camera even when the same
   subject is visible in another. Jointly visible boxes count once in the
   denominator. A best-of-five oracle can inspect labels and cannot be used
   as an automatic operating point.
5. [CHIRLA's annotation process](https://pmc.ncbi.nlm.nih.gov/articles/PMC12852133/)
   uses detector proposals, manual correction and review of tracker IDs.
   People too difficult to identify can lose their labels. An unlabelled
   instant is ambiguous, and a large box around a partial label may be
   unmatched. Separate rival, unmatched and unlabelled-time measurements.
   They can overlap. An accepted rival run can even change rival. Count
   same-rival duration separately.
6. The four-view and seven-view clocks can differ. The frame stamps are
   nominally synchronized at 30 fps. Filename alignment and PTS checks cannot
   certify sub-frame synchronization. Keep costs finite for unexpected routes.
   A camera graph inferred from a single site cannot establish a physical
   impossibility or distinguish an exit from a missing detection.

## Literature and implementation choices

| Work | Relevant idea and limit for this study |
| --- | --- |
| [Deep SORT](https://arxiv.org/abs/1703.07402), [ByteTrack](https://arxiv.org/abs/2110.06864), [OC-SORT](https://arxiv.org/abs/2203.14360) | Appearance, recovery via weak detections and observation-based motion correction address local fragmentation. Keep the same measured input and local tracker in the main comparison so their effects stay separate from cross-camera reasoning. |
| [Wang et al., spatial-temporal Re-ID](https://arxiv.org/abs/1812.03282) | Camera-pair timing can help retrieval. A short travel prior cannot stand in for identity after a long stay, an unobserved route or a missed camera. Compare against the identical appearance system without cross-camera topology. |
| [Zhong et al., k-reciprocal encoding](https://openaccess.thecvf.com/content_cvpr_2017/papers/Zhong_Re-Ranking_Person_Re-Identification_CVPR_2017_paper.pdf) | Shared neighborhoods contextualize a pair. In video a neighborhood can be filled by near duplicates of one local track. Keep a direct seed comparison and evaluate persistent confusions. |
| [Li et al., Visio-Temporal Attention](https://openaccess.thecvf.com/content/ICCV2021/papers/Li_Visio-Temporal_Attention_for_Multi-Camera_Multi-Target_Association_ICCV_2021_paper.pdf) | Other candidate tracklets carry useful negative as well as positive information. Same-time evidence matters in overlapping views. A small single-site corpus gives limited support for fitting a large attention model. |
| [ReST](https://arxiv.org/abs/2308.13229) and [GMT, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhen_GMT_Effective_Global_Framework_for_Multi-Camera_Multi-Target_Tracking_CVPR_2026_paper.pdf) | Both challenge a rigid local-then-global pipeline. Treat local track IDs as uncertain evidence. GMT jointly uses cross-view alignment and global association in overlapping views. The present query can leave every observed view, and reliable world coordinates are unavailable. |
| [HOTA](https://arxiv.org/abs/2009.07736) and [TrackEval](https://github.com/JonathonLuiten/TrackEval) | Detection, localization and association need separate scrutiny. Here the output is one optional measurement, with several correct simultaneous boxes and one chosen seed. Full-scene HOTA and IDF1 require a different output and matching contract. A one-query F1 is never labelled IDF1. |

These are design references. No published tracker score is used as a measured
comparison. No external tracking code was copied. [TrackEval](https://github.com/JonathonLuiten/TrackEval)
is MIT. [GMT's repository](https://github.com/FoxCanned/GMT) lists multiple
license files. Treat pretrained checkpoints, code and training corpora as
separate rights questions. See [the inherited component notices](handover/notices.md),
[the optional descriptor](appearance.md) and
[the upstream Intel clarification](https://github.com/openvinotoolkit/open_model_zoo/issues/4059).
The last confirms the embedding weight licence and leaves training-set
provenance unresolved.
