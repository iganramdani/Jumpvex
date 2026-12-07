# AI-08 annotation provenance

Coverage currently includes 22 of the 115 training videos across 12 source groups,
with 41 labeled intervals (21 negative). Three videos use historical human
annotations and 19 have newly inspected intervals. The other 93 videos require
source-video review. Partial intervals do not establish full-video coverage.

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

## Gym, indoor and outdoor source review on 2026-12-07

All three sources were downloaded through Drive using the IDs below. Overview
frames were sampled once per second. Each labeled half-second interval was then
inspected in all 15 decoded frames, including visible foot/rope motion and any
edited freeze frames. Interval labels describe source-video time and carry no
new full-video count verification.

| Video suffix | Drive ID | Active window (ms) | Negative window (ms) | Review findings |
| --- | --- | --- | --- | --- |
| `054258_297` | `1ZMTRrCuU7bU7Vl7KEh-lruN8_ANmMKAB` | [1000,1500) | [11500,12000) | Rhythmic rope skipping, followed later by a black Instagram title screen without workout imagery. Source watermark reads `PADMAJ.LIVE`. |
| `054959_748` | `150O8BGhXdW1ZU-RLXNGkC_rq4O9BY8Aj` | [1000,1500) | [12800,13300) | Alternating footwork in the active window. The negative window shows a planted stance and subsequent hand movement at the closing pose. Repeated frames are part of the edit. Source watermark reads `VICUTZA_777`. |
| `055038_529` | `1mSWk6cw-rSim-1y3cadMiDAF0w9XQFMK` | [1000,1500) | [12000,12500) | Rope skipping with alternating footwork, followed later by walking and touching the upper arm while holding the loose rope. |

The courtyard clip has a `SKIP_WITH_ALOK` source watermark and shares the green
doorway, courtyard floor and pillars seen in previous courtyard sources, from a
wider angle. It is conservatively assigned to `source-courtyard-green-door`.
The other two group identifiers use the visible source watermarks. Grouping
describes recording sources and scene context, without assigning a person's identity.

The historical note for `054959_748` ends active skipping at 10.9 seconds. This
was initially disputed from the overview; the dedicated frame review below now
provides bounded active and negative intervals around the transition. The
historical whole-video jump count has not been recounted.

Raw container durations are 14.913125, 17.445104 and 17.398646 seconds respectively.
All labeled intervals fit inside both source and manifest durations. Black outro
and frozen-image negatives are distinct from real standing/walking negatives.
Inspection of the tracked `features_v18.jvxbin` confirms zero cached frames in
the black outro window, and 15 frames each in the other two negative windows.
The black outro annotation is available for source-video evaluation but cannot
supply a mined feature window from the current cache.

SHA-256 of the raw MP4s in table order:

```text
cfa349673ad07684e5fbbb04ff3f31853fdd765abb69aaf1428f099fb62b4180
f1228320b1ae65083ac71c846997270ea91543e1fe47aa03aa90d14b99bd1fda
a2e785721d040339888d5115d4dcb429360912d983a899497b67c0e1282e5a8f
```

## Additional gym and tutorial source review on 2026-12-07

Each listed window was reviewed as a continuous 5-fps frame sequence; source
durations come from decoded media. Source usernames are used only as recording
group hints, not as identity verification. The tutorial video's opening
demonstration is left unlabeled because its rope motion is not consistently
visible; only the later, unambiguous skip segment is labeled.

| Video suffix | Drive ID | Active window (ms) | Negative windows (ms) | Review findings |
| --- | --- | --- | --- | --- |
| `054122_000` | `1X9OOUvjtqSlc3qy1JgU_kAbvQ9G7fo5l` | [2800,36700) | [0,2800), [37000,40800) | Weighted-ankle gym skipping with continuous rope cycles and single-leg variations. Opening preparation and the closing Instagram card are negative. Watermark `ELDIONBALLABANI`. |
| `055328_443` | `14IxWLG49FWfZsRL5W0eKBpPDcB96wWOr` | [200,15400) | [16000,19300) | Gym rope work with alternating footwork and side-swing transitions; closing branded freeze/card is negative. Watermark `MACKANTG`. |
| `055205_353` | `1eIXIvZbnEG6MRGkwAlXIAY3g6l23u3AY` | [22800,32800) | [20000,22400) | Tutorial-style source. The reviewed 20.0–22.4 s lead-in shows setup/walking; clear rope skipping resumes at 22.8 s. Earlier hopping demonstration remains unlabeled. Watermark `VICUTZA_777`, grouped with its other source clip. |

Decoded durations are 40.883333, 19.373125 and 39.536042 seconds. The current
feature cache contains 1,222, 577 and 1,181 frames for these sources
respectively. Interval windows are half-open; unknown portions remain
unlabeled. The source clips do not provide new verified whole-video jump
counts.

SHA-256 of the raw MP4s in table order:

```text
7b2b80486c37a5ee2ff74c347882f40aff026a0ef32195ad854d5bdccf18361e
5e4b21af01afff6766720abcb198a99f9fbdf1a235b5d279506a1b80eb6cd931
05548bec3e18de6624419b0f707296ac3d5f98893bb91997bc285d510f764598
```

## Timestamp-gap and audio-silent source review on 2026-12-07

The three raw sources below were retrieved by their Drive IDs. Each labeled
half-second interval was inspected across all 15 decoded frames. Overview
contact sheets at one-second spacing were used only to locate candidate
windows. Source groups reflect visible watermarks or the shared courtyard
scene, without identifying people by face.

| Video suffix | Drive ID | Active windows (ms) | Negative windows (ms) | Findings |
| --- | --- | --- | --- | --- |
| `041635_192` | `14z3KXtYIcWUbctyGgeml456kjvEfn_Nm` | [2500,3000) | [33000,33500) | `ALWAYSGHADI` tutorial: a rope pass with airborne feet, then planted feet during an end-card rope side swing. The cached 35,167–37,500 ms gap is outside both labeled windows. |
| `052646_683` | `11vbvHEqKfrSYpLcYL1pR81UDYVNoLGdO` | [5000,5500) | — | Skipping with repeated rope passes in the green-door courtyard. The cache has zero audio flux throughout, so this is a visual-only positive example. |
| `081919_320` | `1vnTmqnfaPiSwstpl05iFwtaJfYk8QqRH` | [27000,27500) | [1000,1500), [19000,19500) | `VICUTZA_777` studio source: planted preparation, bending to handle the rope, then clear airborne skipping. Its cache also has zero audio flux throughout. |

Decoded raw durations are 38.676563, 15.533333 and 66.266667 seconds. The
source inspection does not verify whole-video jump counts. Unreviewed intervals
remain unknown, particularly near scene transitions and the timestamp gap.

Raw MP4 SHA-256 values in table order:

```text
6906ac877141a5fd5a6517c0cfc22915a3c4b0f229e4bde0602d10bb474cfd8e
6c2ce444db5bf21a6ec4905adaed5198d231eb033312cb007d7411deba72921a
8fc4424ee4a01aeaaf56c2bfb86f0b263baa43421b769b10073b9fb26a720360
```

## High confidence-loss source review on 2026-12-07

All three raw sources were retrieved using the Drive IDs below. Every labeled
half-second interval was inspected in all 15 decoded frames. The shuffle
tutorial was additionally surveyed from 0–18 s at 5 fps, with an overview of
its closing card. No rope appears in the dance source; its teacher pseudo count
of 30 is invalid for jump-rope training. The reviewed zero-jump override is
applied to training records and any `#mlkit` variant before target generation,
and cached teacher probabilities are masked for those windows.

| Video suffix | Drive ID | Active windows (ms) | Negative windows (ms) | Findings |
| --- | --- | --- | --- | --- |
| `111720_184` | `1IaR8f81g39_vsDkVIjI810Vw6y4W0RmV` | [7000,7500) | [25000,25500) | `DANIJUMPS` outdoor rope cycles with airborne feet, followed by a dark Instagram card. |
| `034752_989` | `15pun-YUmYDsyHCXz_faZ4uABXXiYoRRx` | [9000,9500) | [15000,15500) | Gym side-profile skipping, followed by a bent-over stationary rope transition. |
| `111930_145` | `13C3yxVS8-BQilyIRJ1-QettNzQS9FmbE` | — | [6000,6500), [13000,13500) | `SHUFFLEFLOWSTUDIO` low-impact shuffle tutorial, with Charleston/V-step/T-step footwork and no rope. Count 30 came from a teacher pseudo label. |

The raw durations are 28.943542, 19.814479 and 21.603125 seconds. Group IDs
use source watermarks only. The source-level override does not modify the
binary feature cache or historical pseudo-label file; the current checked-in
models still reflect the earlier training set until retraining occurs.

Raw MP4 SHA-256 in table order:

```text
07627be887f2c4a00e51b530f3264b0d1d0427bf20eb4aea412514c725039f1b
83c43de7cbc65ebead66ff91a8dbd1d707f8f18469ce3cd2a24412b27cfbed20
1a3eb61333c13a7e8a1770d6b8e52fdce7a52291ac5850c2eac8edb60aa4a637
```

## Dedicated activity-boundary review and three additional sources on 2026-12-07

The cached raw MP4 for `054959_748` matches the SHA-256 recorded above. All 105
decoded frames in [9500,13000) ms were inspected in presentation-timestamp order
at 30 fps, including repeated frames from the edit. Rope skipping continues
through the airborne phase at 10900 and 10933 ms, followed by the final landing.
The old 10900 ms cutoff therefore truncates a visible jump. The reviewed
[9500,11000) interval is `active`. The transition [11000,11100) stays unlabeled;
these annotations do not assert an exact sub-frame cessation time.

From 11100 ms the feet remain planted while the rope swings to the side, followed
by a bow. This newly reviewed [11100,12800) range joins the previously reviewed
[12800,13300) negative window, producing one `negative` interval
[11100,13300). The rest of the source remains unchanged and the historical
whole-video count of 28 has not been reverified. The source group remains
`source-vicutza-777`.

The following three sources were fetched through Google Drive using their
manifest-linked IDs. One-second overview sheets located candidate intervals;
every decoded frame within the windows below was then inspected at 30 fps.
Each half-second window contains 15 decoded frames; the 1500 ms pause window
contains 45. Labels apply only to the listed half-open source-time intervals.

| Video suffix | Drive ID | Active windows (ms) | Negative windows (ms) | Findings and grouping |
| --- | --- | --- | --- | --- |
| `052648_939` | `1ZWwvqLG5kbOoPXQRdU600rpTbPTzARDG` | [5000,5500) | — | Repeated rope cycles and visible airborne phases in the green-door courtyard. Matching doorway, pillar, steps and floor context place this source in `source-courtyard-green-door`; cross-video personal identity is not inferred. |
| `054319_730` | `16pyYYUxSnouemJMO37CpFaz8519E9seo` | [1000,1500), [12500,13000) | [24000,24500) | Two edited gym shots contain airborne rope skipping. The closing negative is an edited frozen workout image with an Instagram overlay, not a real standing example. Both shots stay together as `source-isa-strengthx`, based on the visible `ISA.STRENGTHX` watermark. The cut near 11 s remains unlabeled. |
| `055036_328` | `1XFI6wfGcMNEECJYNPBS1BeQM87cOVKGj` | [5000,5500) | [14000,15500), [25000,25500) | Indoor high-knee rope skipping, followed by a planted wide-stance knee/hip movement pause with the rope hanging rather than passing beneath the feet. The separate closing negative is an edited frozen image with an Instagram overlay. Visible `LIAHSTO` watermark supplies the source group `source-liahsto`. |

Decoded container durations are 14.511066, 26.736771 and 27.387188 seconds,
respectively. All added boundaries fit both the decoded media and training
manifest durations. A watermark groups recording sources; it is not verification
that athletes across different source groups are distinct. Full-video jump
totals have not been recounted. Unlabeled gaps must remain masked in future
training integration, and frozen outros must remain distinguishable from
physical non-workout negatives when reporting negative-mining coverage.

The existing feature cache supplies 15 frames in every new half-second window,
45 in the indoor pause, 45 in the boundary-review active interval and 66 in its
extended negative interval. No feature extraction or model update was needed
for this annotation review.

Raw MP4 SHA-256 values in table order:

```text
dcfb624b83e91aeed969ec4375b7b6ad1154d285def7dcca63b0b5a2b2d7b681
7a1965f08c930b52049aecd42865f5b15849df5f3cc7ad1ac471418acb183f30
23eb0ed2be6c2e667854f0c36d33d449da8671ef6a9cd8c0ce64c246a6d907d6
```

Validation uses `test_annotations.py` and `validate_annotations.py` to check
finite in-bounds intervals, overlap rejection, verified source membership and
exclusion of reserved hold-out filenames. Only training sources were reviewed;
no calibration, hold-out inference or threshold search was performed.
The separate hold-out integrity check passes for 21 reserved videos with zero
filename leaks. These structural checks do not establish athlete-level
independence across the still-incompletely-grouped dataset.
This annotation update does not establish model Release Gate readiness.
