# AI-08 annotation provenance

Coverage currently includes seven of the 115 training videos. Three use historical
human annotations and four have newly inspected intervals. Remaining videos require review.

The three `source-cenxiaolin1` assignments and active intervals were transcribed from
`ground_truth_all_videos.csv`, whose method is `Human Visual + Raw Curve` and whose
notes identify `@cenxiaolin1` and the sprint boundaries. The reviewer field records
that historical evidence. These entries have not received a new video review.

`VID_20261122_052607_947.mp4` was retrieved using its manifest-linked Drive ID
`1CSZss158fltS-fM8twrDxmwAy_VPTsGg`. On 2026-12-07 Codex inspected all 15 decoded
video frames with presentation timestamps in [16500, 17000) ms. Both feet remained
planted while the subject swung the rope. This interval is labeled `negative`.
The initial source-session identifier used its `MY THERAPY` watermark. Review of
three additional clips found matching courtyard layout, green doorway, steps,
camera viewpoint and floor landmarks. These four clips now share the conservative
`source-courtyard-green-door` source group to keep related recordings together.
This grouping uses scene context. Cross-video athlete identity remains unverified.

The raw video duration is 17.3439 s while the training manifest duration is 17.2 s.
The annotated interval ends before both duration limits. Other intervals from this
video remain unannotated. The full-video jump count has not been reverified.

CSV validation establishes structure, boundaries, and manifest membership.
Reviewed coverage is incomplete for cross-validation and release qualification.

## Additional frame review on 2026-12-07

Each MP4 was fetched from the Drive ID in `ground_truth_all_videos.csv`.
One-second overview frames were inspected for context, followed by every decoded
frame in each interval listed below. Only the intervals listed in `intervals.csv`
receive labels. Full-video jump totals have not been recounted.

| Video suffix | Drive ID | Inspected window | Findings and labels |
| --- | --- | --- | --- |
| `052613_168` | `1HldgzdvOJUyQSbtT0kHnhFExcF_1SxPQ` | [12000,13000) ms, 30 frames | Side swings with feet planted in [12000,12300) receive `negative`. Visible airborne phases and landings in [12400,12900) receive `active`. The inspected second contains jumps and cannot be labeled wholly negative. |
| `052624_470` | `1HgyfLgmUb8KeVX1-byk5k9z01lfRRjQ2` | [15000,15900) ms, 27 frames | Subject turns and walks after skipping, with rope swinging and no jump. Receives `negative` for jump detection. Walking steps remain present. |
| `052629_070` | `1k2j_plAr_hM2LzNGaLtsj525VwUq6jcb` | [7500,8500) ms, 30 frames | Subject bends to retrieve dropped headphones while feet remain grounded. Receives `negative`. |

Raw container durations are respectively 18.713878, 16.136463 and 12.932109 s.
All annotated boundaries are inside both the raw duration and the manifest duration.
Unlabeled gaps remain unknown and must be masked during future training integration.

SHA-256 of the reviewed raw MP4s, in the table order above:

```text
b9c5faba22f209b975fc0ab12d9826d2d7a3d0b1605e9016acc9fc63d57ff83d
75b897323310842c0fd09b6d5557c355be65e20e0645bb4349ec9e2786acecb1
f1a107fb96874165787e2f80e777afe76a929d4b1fc43711b0e6f3b3f1ead107
```
