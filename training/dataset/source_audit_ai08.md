# AI-08 source audit — 2026-12-07

The companion [CSV](source_audit_ai08.csv) inventories all 115 training videos in
`manifest_all.tsv`. All 115 have a source Drive ID in the 64-video human-count
table or the available Drive folder listing. This is an index of source
references, not proof that every raw video was visually reviewed.

The audit reads every record in `features_v18.jvxbin` and records frame count,
last cached timestamp, timestamp gaps over 1000 ms, distal confidence below
0.40, and zero audio-flux share. These are feature diagnostics, not verified
active/negative labels. `visual_review_status` separates 112 videos with new
frame reviews (110 with labeled intervals, two with unknown windows) and three
with historical count annotations. No source-indexed-only entries remain. The 51 additional counts are teacher pseudo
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

The timestamp-gap source, both audio-silent sources, and three high confidence
loss sources received short frame-reviewed intervals in `intervals.csv`.
The source `VID_20261128_111930_145.mp4` is a shuffle tutorial without rope;
its teacher pseudo count of 30 is overridden to zero at training time by
`verified_zero_jump_sources.csv`. Source video must
be inspected before assigning training intervals or source groups. The frozen
hold-out set is excluded from this inventory and from calibration.

The next ten source-indexed entries received bounded frame reviews on 2026-12-07.
Five skipping intervals and five side-swing/boxing-footwork intervals were added;
exact boundaries and source hashes are recorded in `annotation_provenance.md`.
After that batch, annotations covered 58 videos in 28 source groups, with 78 intervals
(38 negative). Partial review does not verify a whole-video count.

A further fifteen source-indexed entries received frame reviews on 2026-12-07:
eleven active and four negative [2000,2500) ms intervals. Coverage is now
73 videos, 35 source groups, and 93 intervals (42 negative). The Drive reference
for `VID_20261125_163053_520.mp4` is a ZIP containing the exact-named MP4;
provenance records both archive and extracted-video hashes.

The next 21 source-indexed entries were frame-reviewed on 2026-12-07. Twenty
[2000,2500) ms windows were labeled (two active, eighteen negative). The
distorted `VID_20261128_111648_840.mp4` window remains unknown and has zero
labeled intervals despite its frame-reviewed status. Current grouping covers
94 videos in 52 source groups; 113 intervals include 60 negatives. Only bounded
windows were reviewed, without new whole-video count verification.

All final 21 source-indexed entries received bounded frame reviews on 2026-12-07.
Twenty windows were labeled (seven active, thirteen negative); the children's
gym window `VID_20261130_024408_620.mp4` remains unknown because rope detail is
insufficient. Together with the earlier unknown window, two frame-reviewed
sources have no labeled intervals. Source-audit coverage is 115/115: 112 newly
frame-reviewed sources and three historical-count sources. Grouping covers all
115 videos in 66 groups; 133 intervals cover 113 videos and include 73 negatives.
This is bounded source review, not full-duration labeling, verified whole-video
counts, or established athlete-level independence.
