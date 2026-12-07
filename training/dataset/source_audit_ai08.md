# AI-08 source audit — 2026-12-07

The companion [CSV](source_audit_ai08.csv) inventories all 115 training videos in
`manifest_all.tsv`. All 115 have a source Drive ID in the 64-video human-count
table or the available Drive folder listing. This is an index of source
references, not proof that every raw video was visually reviewed.

The audit reads every record in `features_v18.jvxbin` and records frame count,
last cached timestamp, timestamp gaps over 1000 ms, distal confidence below
0.40, and zero audio-flux share. These are feature diagnostics, not verified
active/negative labels. `visual_review_status` separates thirteen videos with new
frame-reviewed intervals, three with historical count annotations, and 99
that remain visually unreviewed. The 51 additional counts are teacher pseudo
labels and must not be presented as human-verified ground truth.

Priority findings:

- `VID_20261123_041635_192.mp4` has a cached timestamp gap from 35,167 to
  37,500 ms (2,333 ms). A session-aware decoder must reset at this boundary.
- `VID_20261122_052646_683.mp4` and `VID_20261128_081919_320.mp4` have zero
  audio flux in all cached frames. Audio-based consensus cannot be required for
  every true jump in these sources.
- The largest fraction of cached frames below distal confidence 0.40 is 12.60%
  (`VID_20261122_111720_184.mp4`); the next are 10.75% and 10.59%. Confidence
  segmentation needs a fallback for short low-confidence stretches.

The timestamp-gap source and both audio-silent sources received short
frame-reviewed intervals in `intervals.csv`. Next visual-review priority is
unreviewed clips with elevated confidence loss. Source video must
be inspected before assigning training intervals or source groups. The frozen
hold-out set is excluded from this inventory and from calibration.
