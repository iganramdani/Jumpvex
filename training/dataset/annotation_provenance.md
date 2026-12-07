# AI-08 annotation provenance

Source grouping now includes all 115 training videos across 66 source groups,
with 133 labeled intervals (73 negative) covering 113 videos. Three videos use
historical human annotations, 110 have newly inspected labeled intervals, and
two have frame reviews whose windows remain unknown. All 112 sources that lacked
historical annotations have now received bounded frame review. This reaches
115/115 source-audit coverage, not full-duration annotation or count verification.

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

## Additional review: 054403_520

On 2026-12-07 the Drive source `1uLSiwemd05vQHknS-I6ULRYi-VEB6SIH`
(SHA-256 `0ab677f25d32a51c6d22595e226158644d692a3a906e4b41c1ae3faa9716d1bc`)
was surveyed at three-second spacing and all 15 decoded frames in
[12000,12500) ms were inspected. This interval shows airborne rope skipping
and is labeled active. The visible ELDIONBALLABANI watermark matches the
existing source group; full-video count and remaining intervals are unverified.

## Additional frame reviews on 2026-12-07

Each source below was inspected over all 15 decoded frames in [2000,2500) ms. The windows show rope rotation and airborne skipping. Other intervals and whole-video counts remain unverified. Watermarks are source hints, not proof of athlete independence.

| Video | Drive ID | Group | Raw MP4 SHA-256 |
| --- | --- | --- | --- |
| `VID_20261122_054519_197.mp4` | `1z_d0-u0BAJS-718Tt9R1C1BVfDOBEEar` | `source-nawatobichanpuru` | `fb5c82df4d887ad98c67558d4e9480cf9431977a36d5b736f9633acf703832a5` |
| `VID_20261122_055318_178.mp4` | `1nnVJjGnKF4bZz-YOc05xaGee0Wsp29r9` | `source-mackantg` | `cdfd5384a4ac1e3c47b7356693ebf8ff6cbec6a103153ac40f462df3ab01fa76` |
| `VID_20261122_055324_085.mp4` | `1ELGCpEzx7GyVX5ERUOySRdK_82Knjna7` | `source-mackantg` | `4c50e1d9ba657aed3f8eba9f00a5400eaaa50ac2f71cca989b3840783188bb46` |
| `VID_20261122_055354_868.mp4` | `1zeaOI-OGfoHgHmOLwSpgUsFjYklxwsvb` | `source-mackantg` | `1c937b784279cf0f95a0d3c48e6cf96a9d1983e9b31bee818051272148579859` |
| `VID_20261122_055415_506.mp4` | `1Sblw21gL5mjN1QqcFuFZxNGsAKTaekQp` | `source-mackantg` | `e3c8928d60c3d2e41555dddd9bb295db1d7467caf82303d277d419e9db7499a1` |
| `VID_20261122_055429_412.mp4` | `1OdfLYIrK6NUJ0D9ZFvzyUdm0cG7yF4cb` | `source-mackantg` | `bdf89e0862497e60e78b2d8cfb0ab1616c0c6ffdfaca9dd5bee7aca7c189ee15` |
| `VID_20261122_055507_107.mp4` | `1S2v12XNgkj-9kFXRhKGUShNrar1V4BbF` | `source-mariya-khalikova` | `1b6ba46ad286ee31edc48c0a672bb4bbe144dd1a43fa163919a7bf012a7be467` |
| `VID_20261122_055532_306.mp4` | `1kRj0Z7RFm1NQsrrMMg8brZvRkggm-zZo` | `source-mariya-khalikova` | `d32bb439bf477205dfb37085f45b7fbfe23a5bb876f95fdd91c7045791f5779f` |

## Training-only negative peak mining on 2026-12-07

`mine_negatives.py` ran the checked-in Studio ONNX model on the existing
`features_v18.jvxbin`, resetting inference at timestamp gaps and non-increasing
timestamps. It used the existing 0.54 Studio score threshold, without tuning,
and selected raw peaks only when their timestamps lay in reviewed negative
intervals. The resulting `mined_negatives_ai08.json` records input SHA-256
hashes, interval coverage, frame indexes, scores, source groups and whether the
baseline kinematic gate accepted each peak. It contains 54 raw candidates, 43
accepted by that gate; seven accepted candidates occur in `054122_000`.
One reviewed black-outro interval (`054258_297`, [11500,12000) ms) has no
cached feature frames and cannot contribute candidates. The reviewed windows
include edited frozen outros as well as physical non-workout activities.

The gate result is based on session-reset inference and is not an official
hold-out result or a separately calibrated decoder. At the time of this regeneration, source grouping covered all 115 of 115
training videos; group identifiers reflect scene and watermark evidence rather
than confirmed independent athletes. These candidates have not been integrated
into target generation, used for retraining, or evaluated for model improvement.

## Additional training source reviews on 2026-12-07

Each listed interval [2000,2500) ms was inspected in all 15 decoded frames. Watermark-based source groupings do not prove athlete independence; other intervals and full-video counts remain unverified.

| Video | Drive ID | Label | Observation | SHA-256 |
| --- | --- | --- | --- | --- |
| `VID_20261122_111157_360.mp4` | `1ZtpGSHpQJ3TTelFfOws3iyS3ekEAelDG` | negative | footwork demonstration while rope is held; `source-alwaysghadi` | `ee2ce77778353c843cb147d9b3828eb11ee5616b225a75c89468768012de2ea4` |
| `VID_20261122_111219_148.mp4` | `1z7nTxR7Ey7KwboqY7KvKAyHNi78HjqC1` | negative | footwork demonstration with rope gathered; `source-alwaysghadi` | `410c9f86ac51ead83a617d1a6cc7419bf96ff9634e0063c720a648d54b6ab581` |
| `VID_20261122_111819_109.mp4` | `1UsFPEsZGVdxzra3pjU5wHheEyuyOcZg6` | active | outdoor skipping; `source-carolinna-stg` | `4cac0d7f5a0bfb4b3060b28e93c881fe9b97f495f36b37f6d8f2eea36831cc73` |
| `VID_20261122_112203_489.mp4` | `1ejkb73OX2LWhyuaRNuhDzmpx_jQAzzGg` | active | two athletes skipping; `source-jumpropesisters` | `32d09406944688384a2207d9411330cbc86969e0941a7ffcd0cf2cd28fb29fa0` |
| `VID_20261123_034736_786.mp4` | `17HSn2ERkOyWFpUEgsThH03qjaFHoiUG9` | negative | stationary pose without rope skipping; `source-violetta-komarevtseva` | `293653b4d9423da66f164a2e600bea97b81bc2e499983ea65d86ca3fb1ca3ca3` |
| `VID_20261123_034742_675.mp4` | `1KeA_P02UQQAXhR20yq22iXRdcfQJqdMo` | active | gym skipping; `source-padmajlive` | `08f971bb4c8a89ce35e2fb6cadc546290e893aae5681ab99afad4c487ff39b4e` |
| `VID_20261123_035446_000.mp4` | `1du4QWnGqA2q_jUkMwlz3lH6GJLc2kC_F` | negative | stationary rope side swing; `source-pulei-seque` | `9709bc890fd42329aebbc8e46947a8a42c6d894e958581da862ab20ef24edc8f` |
| `VID_20261123_035703_026.mp4` | `11UCTOCFi1x4o6-ijO6-G1ZvlaRxVriDP` | active | rope skipping; `source-pulei-seque` | `4d1678fefbc61d0408b32b707e7f9f550ee8bb2705ae9d4e38768ab895daa47b` |
| `VID_20261123_040113_716.mp4` | `1VQ0gkdoMEVbkaXuCLv9Nku54DtV78Bib` | negative | walking while holding a rope; `source-violetta-komarevtseva` | `e90ded9797b3f9951a191f369d022b32d123889053f20ee2a8beae4fd2ca5739` |

## Additional training source reviews, 2026-12-07 (second batch)

Every decoded frame in [2000,2500) ms was inspected (15 frames per source). Labels describe these short intervals only; full-video counts and other intervals remain unverified. Watermarks group recordings but do not establish athlete independence.

| Video | Drive ID | Label | Observation and group | SHA-256 |
| --- | --- | --- | --- | --- |
| `VID_20261123_040339_484.mp4` | `18vb9JJ1IK5nzWE7w0fogeTasXfabYwNT` | negative | planted footwork demonstration, no rope pass beneath feet; `source-gautam-sharmaz` | `44920df4bb52d936356401d1f65a68d17cdddc57e2ce1a361c7ade1225c2d7e6` |
| `VID_20261123_040449_013.mp4` | `1oj-29Q6nKRi8h-1qk4kwnLlDv1XjeUYc` | active | rope cycles with airborne footwork; `source-splx-3002` | `799f8dfd543eb8a9e5a901d271596e7374c59613a5857e18c1c931f4787b1e27` |
| `VID_20261123_040633_539.mp4` | `1cUcpfs3X24IE6oRpmk5fQfpQa_aXjpGv` | negative | footwork while rope remains held near the floor; `source-adelele` | `59f4e6b3a1138a4a2e0b800908e930c7c7268f19d093b38842aed1881c816b9c` |
| `VID_20261123_040730_979.mp4` | `1LQa4zMl69m2P9YPb8luC6eepst0KeIgO` | negative | rope held while demonstrating footwork; `source-alwaysghadi` | `74ef4387a0d3d6a5d3b970234bf4ce20fca333c804e3211d3a2ef72635700b19` |
| `VID_20261123_040824_167.mp4` | `1Mdzx_kVwFa-Ax2tc5yBu7kxILjsLpBzY` | negative | repeated still frames of rope held behind shoulders; `source-alwaysghadi` | `187459bf92a2a13e89d19a9bb4c32e5dc8062f1d418b2bcad441dd1566d47feb` |
| `VID_20261123_040935_458.mp4` | `1nvbrTevHcg8p6-z70PugtYxSWbzAmhN5` | negative | boxing footwork without a rope; `source-abdumalik-khalokov` | `02ecc7012f0369a7f2023c1341089a993b2fa2b9ab0a0ebe131f3d5acd9ba774` |

## Two additional source reviews, 2026-12-07

The raw MP4s were retrieved from the audit's Drive IDs. One-second overview frames
established context; the labeled windows were then inspected in consecutive frames
at 10 fps. Labels apply only to the windows below, not to whole-video counts.

| Video | Drive ID | Window (ms) | Label and observation | SHA-256 |
| --- | --- | --- | --- | --- |
| `VID_20261123_035306_912.mp4` | `1wnfclB__yittJqRl_D7xCAkcZ2EzlymQ` | [8000,8500) | active: airborne alternating-foot skips with rope rotation; visible `BRITT.JUMPS` watermark establishes `source-britt-jumps` | `0596a9570d1b66c50f86abd4197a84a1cfdfbfbac0a29d5fdc28416d0e3bd9ec` |
| `VID_20261123_035306_912.mp4` | same | [18000,19500) | negative: feet stay grounded during rope side swings and walking | same |
| `VID_20261123_040134_878.mp4` | `1TrUFNdW6T_wCR2bW_NJ9wotSezYdm0Kp` | [0,700) | negative: rope is handled while both feet remain planted; visible `GAUTAM_SHARMAZ` watermark matches existing `source-gautam-sharmaz` | `2201f0962279c8f6ee2568bb839405aaa0f8dc55c7f04f1ce7cccae07d6795ba` |

The first clip decodes to 23.767 s and the second to 20.767 s. All three
half-open windows fit within both decoded and manifest durations. Other motion,
including the second clip's boxing-footwork sequence, remains unlabeled.

## Next ten training source reviews, 2026-12-07

The next ten `source_indexed` entries in audit order were fetched from their
Drive IDs. Every decoded frame in [2000,2500) ms was inspected (15 frames at
30 fps per clip). Only [2300,2500) of the second clip is labeled because the
earlier frames contain a transition from skipping to a side swing. Labels are
partial interval reviews, not new whole-video counts. Boxing footwork negatives
may contain airborne steps but no jump-rope events. Watermarks establish source
groups, not verified athlete identity. Uninspected portions remain unknown.

| Video | Drive ID | Group | Window (ms) | Label and observation | Decoded duration (s) | Raw MP4 SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `VID_20261122_055703_487.mp4` | `17O5GpaeeQrMG6QGm7GQJtGUMnligDtg9` | `source-violetta-komarevtseva` | [2000,2500) | active: Rope cycles with airborne alternating-foot skips; VIOLETTA.KOMAREVTSEVA watermark. | 18.233333 | `29c233d31e57b29583099a65ba29469c40770294cf95f6b04b57b075a1b744de` |
| `VID_20261122_060059_822.mp4` | `1cF2fHVgSX0fYE9LtavN8ZWWmFep0Soha` | `source-adelele` | [2300,2500) | negative: Grounded wide stance and side swing; ADELELELEEEEE watermark matches the existing adelele source. | 15.100000 | `fa930bc54b037004dde4cf77674b28bd71a0bf86d96c34c677516acf1ebf3c25` |
| `VID_20261123_040328_280.mp4` | `18QsI4SW6-4eTYrz1uco1_5yhTyAF7XKg` | `source-dnevniknastii` | [2000,2500) | active: Airborne rope skipping outdoors; DNEVNIKNASTII watermark. | 35.566667 | `69b6cad6d6dda1747435cb2a121667fbbc7f2800a7604567b9d687505caadc86` |
| `VID_20261123_040453_610.mp4` | `1DUMVsJ6W_L_b6EvUazphjcmfLN4alU0R` | `source-alwaysghadi` | [2000,2500) | active: Rope rotation and airborne skipping in gym; ALWAYSGHADI watermark. | 34.266667 | `f25b58aae3e5cfb5097961b02e04ee0644345eac78ffb368dd6d8a5db2c98bbd` |
| `VID_20261123_040631_603.mp4` | `1x47FU5tecnIPg6XR2ecPBVC2hEYZmVdo` | `source-svenkristoper` | [2000,2500) | active: Two-foot airborne rope skips in garage; SVENKRISTOPER watermark. | 63.933333 | `7f2519cbb719d30ea2efad126af16f4cf8ea166c10d0d7496af1f8d03613a37c` |
| `VID_20261123_040943_357.mp4` | `1u77y7ijnsvqQTyVDluCXn28nG2qlidXc` | `source-boxernaghiyev` | [2000,2500) | negative: Agility-ladder boxing footwork without a rope; BOXERNAGHIYEV watermark. | 17.533333 | `a0bf5c2f64dfa8c8daf8f28442cef00a73cf98266797be513ef007eaf1cf66bf` |
| `VID_20261123_041057_815.mp4` | `1VLPyayoJF8CPH4_0mbm-Bz2f0ey2ZLyT` | `source-farxod-coach-boxing` | [2000,2500) | negative: Boxing footwork and punches without a rope; FARXOD_COACH_BOXING watermark. | 17.333333 | `5a9fb83dd6b05b5235b5b95dae0c8dc0b439579cbad5692756f0888beab4a355` |
| `VID_20261123_041108_722.mp4` | `1xj-we1WoYtNcIhvooG3G0s-PJ_jy65dn` | `source-igor-ivanchenko` | [2000,2500) | negative: Outdoor boxing footwork without a rope; IGOR_1VANCHENKO watermark. | 45.633333 | `3039a6fea37ae61db85366644ad2b92d9ff6bc7590be4759f5690b2d0d3cf423` |
| `VID_20261123_041309_140.mp4` | `1LtTb-qclDf9PhQwIV9TC4akjIdTgZKeo` | `source-alwaysghadi` | [2000,2500) | active: Rope passes beneath airborne feet; ALWAYSGHADI watermark. | 13.966667 | `38fe9e0e4b09851a3299608d1647166a1bfb6f931aeb01026b0b671edf1600d9` |
| `VID_20261123_041415_375.mp4` | `1jLeM0rU6k-RgISMJe4vMaBlxzfyg9xdL` | `source-alwaysghadi` | [2000,2500) | negative: Grounded dance steps and one-handed rope side swings without a pass beneath feet; ALWAYSGHADI watermark. | 35.900000 | `27601b76da1c270748e02479dc211154a84971919d4fb4d28822107b8a025892` |

Mining was regenerated with the unchanged Studio model and 0.54 threshold. It
now covers 38 negative intervals and yields 35 raw peaks (26 pass the baseline
kinematic gate). One interval still lacks cached frames. Annotation validation
and all five mining unit tests passed. The unit-test command used
`PYTHONPATH=training/vm_pipeline` to resolve the existing script imports;
no pipeline source changes were needed.

## Next fifteen training source reviews, 2026-12-07

The next fifteen `source_indexed` entries in audit order were fetched from their
Drive references. All 15 consecutive decoded frames in [2000,2500) ms were
inspected per source (30 fps). Only this half-second window receives a label.
The labels do not verify whole-video counts. Watermarks group recording sources
and do not establish athlete identity or independence. Footwork negatives can
include airborne steps without a jump-rope event. Other intervals remain unknown.

The Drive reference for `VID_20261125_163053_520.mp4` returns a ZIP archive
containing a diagnostic CSV, a screen recording, and the exact-named source MP4.
The exact-named MP4 was extracted for review; the screen recording was not used.
The archive SHA-256 is `a0be92ab9db94e91e70b73f38ceb904a97897cf289070523d07e3ab76958a472`.
The table records the extracted MP4 hash for that source.

| Video | Drive ID | Group / visible watermark | Label and observation in [2000,2500) ms | Decoded duration (s) | Raw MP4 SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `VID_20261123_041423_990.mp4` | `1nsv1CAVdGsQHxLoX1WqMYZ-M8oCzV-6T` | `source-alwaysghadi` / `ALWAYSGHADI` | active: Basic two-foot rope skips on gym mat. | 47.833333 | `4d3e133e951f89b9d44ba2959ec49353ae84540f7091b303edc8522573fd4d31` |
| `VID_20261123_041533_326.mp4` | `1UIR-_W0CJYOCWTkvHtx6sUklb5wVvoyb` | `source-alwaysghadi` / `ALWAYSGHADI` | active: Airborne rope skips shown in side view. | 46.533333 | `43c948134d71de0444106f5d49d1d1c7dc204b1964bda0ec7fcf13061a615272` |
| `VID_20261123_041631_919.mp4` | `13X9j_VlMUVZ_PTOaIxrg_oRhBvQmn3os` | `source-alwaysghadi` / `ALWAYSGHADI` | active: Rope rotation and airborne two-foot skips. | 40.433333 | `f6503eb887e1141e1012e87ce648ec3bea2d67ad4c551f372b2b8964b1e879a1` |
| `VID_20261123_041650_213.mp4` | `1ADVKLJREy8apGdp9G3IhsPy2yO7RpNCA` | `source-alwaysghadi` / `ALWAYSGHADI` | active: Rope skips transitioning to alternating footwork. | 44.900000 | `979c964bb9999a483a4697011f90d095bc370a66a55efeba440e613816c25213` |
| `VID_20261123_041653_767.mp4` | `1LA_99SOqOrlFC21hEpR4AmkQtpLPaT9d` | `source-alwaysghadi` / `ALWAYSGHADI` | active: Crossed-arm rope passes with airborne feet. | 19.533333 | `6bd5b6f08c1277179bbc8d37623ef3647b216784ae95fa88165a4aafbbd1e000` |
| `VID_20261123_041828_251.mp4` | `1Erzyy8popEs27Ho9wHN0UN9Gj3EWlBiE` | `source-alwaysghadi` / `ALWAYSGHADI` | negative: Boxing footwork with rope gathered over shoulders; no rope pass beneath feet. | 15.933333 | `2199437152c8b24ad1ae8fc4c9becf41b042bb06b8d5178653df780d6ad48bbf` |
| `VID_20261123_080907_287.mp4` | `1-AHgLx3mD0YZMl_v7WlPVZM_kwHBPAnz` | `source-danijumps` / `DANIIJUMPS` | negative: Footwork while rope lies loose on the ground beside the subject. | 25.633333 | `09ccb17763f62033252d8877240759611a1990b3d6bff823bb3bacf795be06ff` |
| `VID_20261125_163053_520.mp4` | `15yjnEEtEndyc4hN2K6dNC3Xsc3H8p9gJ` | `source-d-lee-1` / `D.LEE___1` | active: Stage speed skipping with alternating feet and visible rope cycles. | 36.033333 | `0dfd0d33d10304084dd2195e18c550d09114addc1b902ec16700c99c66030db2` |
| `VID_20261124_083349_736.mp4` | `1TVKQsOKEz6MigyfZedAzlonlpmTWXFfL` | `source-lianddd` / `LIANDDD_` | active: Crossed-arm skipping followed by open-arm rope cycles. | 19.366667 | `63b4410035462eb21a37be65bed585e80bf1adc663d626f7416b983af804a70b` |
| `VID_20261124_083400_923.mp4` | `1XTIunqMoL2nHLJwV-F8_Ux1AHeh6gqD_` | `source-theropecoach` / `THEROPECOACH` | negative: One-handed side swings with footwork; rope remains beside the body rather than passing beneath feet. | 22.233333 | `9304bdb8bac3df25775572a5bffead38b7b1382f5060c82d54057ae684eed61c` |
| `VID_20261124_083448_396.mp4` | `1eKt1VON9qOI_YWv2ihntuzUcyqjtSTxP` | `source-danijumps` / `DANIIJUMPS` | negative: Walking/footwork with slack rope dragged at the side. | 20.800000 | `612c331ade16aef1ea3a750b89f5e11e8a7852ed341aabcf57359afe31e87fda` |
| `VID_20261125_163005_377.mp4` | `12iTXgAz34xJqGn2Qulr10eFCfd9J4PVz` | `source-ijru-jumprope` / `IJRU_JUMPROPE` | active: Competition speed skipping with repeated rope cycles and alternating feet. | 21.366667 | `d61bdc830c17c35bf9c16a89aa5234bbac6a2b37ac26836bdf9d607434200487` |
| `VID_20261128_042808_887.mp4` | `1FmL3bLvSrwUYtqSubcWkruoEJvHWFETW` | `source-arthur-jumps` / `ARTHUR.JUMPS` | active: Outdoor rope skipping with airborne alternating feet. | 15.533333 | `bd66851e58284d014989096f63bdacd2e00d7a8dd01809bea1d05d45b6279579` |
| `VID_20261128_043248_944.mp4` | `1y2oylWayQI7u8_29COisaXqkYq7U2cy4` | `source-staminabuilder` / `STAMINABUILDER` | active: Gym rope skipping with airborne footwork and crossing transitions. | 33.600000 | `bbaf5b5a6712a79d7a7f3594ad30d83d67dcea2ab3ed520ac06cef47f8621b21` |
| `VID_20261128_045635_193.mp4` | `1RZ4UEwkrBwhyWXRSrPkJfNxZ6xW5RTcZ` | `source-sebastiaogiebt1962` / `SEBASTIAOGIEBT1962` | active: Event rope skipping with repeated airborne phases and visible rope passes. | 51.266667 | `4e099c4717c127ff4002fa89281ad653e8c3ce7be8f368fe8762cd869f24f13b` |

Mining was regenerated with the unchanged Studio model and 0.54 threshold: 39
raw candidates across 42 reviewed negative intervals, with 29 baseline gate
passes and one interval lacking cached frames. Annotation validation and all
five mining tests passed. The test command used the existing pipeline directory
on `PYTHONPATH` and a temporary Python environment outside the repository.

## Next twenty-one training source reviews, 2026-12-07

The next 21 source-indexed audit entries were retrieved using their Drive IDs.
Every decoded frame in [2000,2500) ms was inspected (15 frames at 30 fps).
Twenty windows received labels: two active and eighteen negative for jump-rope
events. Dance and hopping negatives can include airborne motion without rope.
The distorted `111648_840` window remains unknown and is omitted from intervals;
its group uses scene context because the watermark is not confidently legible.
Source watermarks group recordings, not verified athletes. Whole-video counts
and uninspected portions remain unverified; no pseudo-count overrides were added.

| Video | Drive ID | Source group | Label / observation in [2000,2500) ms | Decoded duration (s) | Raw MP4 SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `VID_20261128_045742_748.mp4` | `1MLCQiOR0q2pWZX0Y2HgOgj1kDm0a78wK` | `source-dailydefaultdancson` | negative: Indoor shuffle dance without rope. | 19.033333 | `489a2129a919779b21b0bd7d87a5adb9c8fcd2410d2e38080f8771cdcaee7263` |
| `VID_20261128_045755_315.mp4` | `1aadNgrigZhtrQiGCu_2a1-Kj0w9zaZdy` | `source-shuffleflowstudio` | negative: Outdoor shuffle dance without rope. | 17.400000 | `af8c1db51ae9d44ac979caa6138ed4b9cfd2dc9f1aabb2a66a5051f0a308aa59` |
| `VID_20261128_050035_626.mp4` | `17XZRAtXB6NHKzO1QpAp0mI6CGoCJSPxy` | `source-arinaluisa` | negative: Three-person running-man dance without rope. | 28.533333 | `94c8ae31dc9e98d2753e53ea7ea096fee9108ddabd71af79152dfde954d98d48` |
| `VID_20261128_050126_992.mp4` | `1-H2fnYCGdzVdRDGkUOlvWTnMvKzsnm2_` | `source-derfascia` | negative: Studio footwork without rope. | 19.033333 | `5edae3dddff704d0e994a17193c2ec28c4660fa33043f2cd2491cae8955af501` |
| `VID_20261128_080649_574.mp4` | `1FDy7aA74bcvJB-M84JJ2-R1gDhsr6Gnl` | `source-ann-fit` | negative: Mirror-studio criss-cross shuffle without rope. | 20.300000 | `365a0b58027291eedb8c97c8fdd45c1bbbbeedfc03b93a1d19e7287444599d38` |
| `VID_20261128_080926_708.mp4` | `1fv8imwzrE93g5AnuCR6jubKZM_SOIBmR` | `source-oj-dosantos` | negative: Dance footwork in a dark studio without rope. | 34.966667 | `eb16e5357f6b1677aa3a91c96631db23005e9ed33e40f46359046759bbe67467` |
| `VID_20261128_081158_870.mp4` | `19prEdeUFOVtzeP4vo6FkdcXrs3gE2ZTi` | `source-kk-16707` | negative: Outdoor dance steps without rope. | 34.633333 | `3eeb395e958f2a3f970f5b3b0403b4eb763cde1993d62569379723cee6eacbc2` |
| `VID_20261128_081347_668.mp4` | `1pFs6BW-0jJFIklDTMUX1j0lvT7Qaavnm` | `source-shuffleflowstudio` | negative: Mirror-studio reverse-running-man dance without rope. | 15.300000 | `256b525cc858df0b03c9d6ceb940ec360daeeec05a94c748d78f62e16366939a` |
| `VID_20261128_081358_723.mp4` | `1WfpMdcVzwSrKqYiF22for3VWHO1j-E1y` | `source-fknjakey` | negative: Indoor footwork with hands in pockets, without rope. | 21.433333 | `bd63c95cacc31aa75dc8b0063b5b6f0fdc1808863de982600bce52df137c62b8` |
| `VID_20261128_081546_748.mp4` | `1QGGBdkbZhrBwVWxFMJnJlPMXh_SezMNf` | `source-jennyjustjump` | active: Visible rope cycles beneath airborne feet during gym skipping. | 13.833333 | `583fb05a382c1302f069e1d8ca6a12ecce35401334d85d2759bedf8860e0d0e8` |
| `VID_20261128_082045_942.mp4` | `1rd6SGwMWvqObmfKlCaideqWSxV-bi8_Q` | `source-big-shaggy-benz` | negative: Stadium-step dance without rope. | 19.166667 | `e16dd75bc0a084a252401b0a1a235fc3ec685541f41044c87b154628a12c682a` |
| `VID_20261128_082719_773.mp4` | `1NgNOgsqvH9034HgPwfswZ-aSSZ-h1__V` | `source-charleymcgee` | negative: Standing and gesturing before dance instruction; no rope. | 28.466667 | `93ad358431b9e1bb147449d027fa934dda3694aaa309615cde8e863bc091411b` |
| `VID_20261128_085142_000.mp4` | `1UtlcKYvtnJ4WMpMpYvIraFIZHF_BRPnU` | `source-stevens-jumpness` | negative: Feet remain planted while subject handles rope. | 18.600000 | `5426cc29386eb89fba3eb6f435417bddc0cbb0d95a41d50a7cf339d98754cf19` |
| `VID_20261128_110618_416.mp4` | `1x80az6N7ERSkbrxaPuP7aiasEetJF_zD` | `source-rhythm-training` | negative: Standing and gesturing in a training introduction; no rope. | 31.933333 | `e879f1652f214a74d5513c442c0c8c898d3d8b19537035fca022cf9d49bcf8b7` |
| `VID_20261128_111127_394.mp4` | `1P_lV6WN2ODoMQD4XMGENF22RB4MfMMaT` | `source-alwaysghadi` | active: Visible rope cycles and airborne alternating-foot skips. | 29.133333 | `ff8089e8d97b13cf3091e9d0630f477f378a91417a16eca6a0e03ee65a167116` |
| `VID_20261128_111648_840.mp4` | `1VsnroTbx8bFkJ_Zf0wxlJ04Ppl69dYdC` | `source-dark-wall-hand-dance-111648` | unknown: Distorted framing shows upper-body gestures but does not establish foot motion; interval remains unknown. | 27.066667 | `60a2be5af143d1882aade7e119614aef8a2c2295eabb3e3310e393a20c251f51` |
| `VID_20261128_111710_824.mp4` | `1xhrfqTKWuuzqPueFtla0DhycoO5KKAKj` | `source-barbin-ili` | negative: Standing hand gestures without rope. | 31.033333 | `261048aa6c3e26baa5c767e4d6088816debda10f2dfac1f25f66192ba617e0ed` |
| `VID_20261128_111723_059.mp4` | `1xQ8VUcFGCx3-ocNkprymANKeG03pt87g` | `source-maggiecallahan-rethinkbeauty` | negative: Dance turns and steps without rope. | 18.166667 | `f13160cc8eec7cce99c9f63929891eafdd9b90b92ce8a4c8a9134351c79dcddc` |
| `VID_20261128_111750_386.mp4` | `1Egfp003jMt2WwpfcZxV42uL6VWPUWClm` | `source-vivienne-hartley` | negative: Barefoot studio dance without rope. | 18.600000 | `eaabd49ffc333ef1fd087422d8a3fd68d2d25fa2dab434a84a90e28f0dad9135` |
| `VID_20261128_111820_876.mp4` | `1rVT_lv1rrlVDdSyKwszYPj96sIJeu5E9` | `source-charleymcgee` | negative: Standing hand gestures without rope. | 34.833333 | `7d6c54681befeb1a985a42cc74882f7a7021ebbc27841909f32553088b80dff2` |
| `VID_20261128_111908_653.mp4` | `1HNWm_Gwp3RSbRL4hzXHdyt5qfcrLaeuB` | `source-magda-wronka` | negative: Track hopping drill without rope; camera cuts to a foot close-up. | 19.866667 | `f5e718a9ed5c060aa749461685932cff1efc3d903733134fbede9edab7ba1de1` |

Mining was regenerated with the unchanged Studio model and 0.54 threshold: 46
raw candidates across 60 negative intervals, with 36 baseline gate passes.
One interval has no cached feature frames. Annotation validation and all five
mining tests passed using the temporary environment outside the repository and
`PYTHONPATH=training/vm_pipeline` for the existing script imports.

## Final twenty-one training source reviews, 2026-12-07

All remaining source-indexed audit entries were retrieved using their Drive IDs.
Every decoded frame in [2000,2500) ms was inspected (15 frames at 30 fps).
Twenty windows received labels: seven active and thirteen negative for jump-rope
events. Dance and running negatives may include airborne movement without rope.
The children's gym window `024408_620` remains unknown because rope detail is
insufficient. It receives a source group and frame-reviewed status, but no interval.
Watermarks group recording sources rather than proving athlete independence.
The unwatermarked house-step and pink-rope clips use scene-based identifiers.
The pink-rope studio and tutorial inset in `030849_399` have similar room context;
the main subjects are in different settings, and cross-source identity remains
unverified. No whole-video counts or pseudo-count overrides were added.

| Video | Drive ID | Source group | Label / observation in [2000,2500) ms | Decoded duration (s) | Raw MP4 SHA-256 |
| --- | --- | --- | --- | --- | --- |
| `VID_20261128_112005_510.mp4` | `1RdAAYLm8OcCN2qOUnMn955Bm3XZ61IFu` | `source-buzz-rental` | negative: Farmer dance steps without rope. | 29.533333 | `2be4b40b68aa884f2445b996498cbf965fd165e5bdd0ae3e450d24eb4758ce86` |
| `VID_20261128_112031_395.mp4` | `13VdDcaPk2PaIFhhB5jDnISrmXXYRfS1G` | `source-magda-wronka` | negative: Running/bounding drill on track without rope. | 24.133333 | `75b13327056050b866d4b9baa5cc896bcc39e5079cc7ed6e0c559ff376ae7aa1` |
| `VID_20261128_112129_393.mp4` | `1XnASdehaXq6n6INxZKk-3k6cH7GoE49e` | `source-shufflesavvy` | negative: Beginner dance steps without rope. | 24.833333 | `03bbbf92f877a8318567efab7fbf6ea640f2055a9c6d29601ccc73f83ffc2bd1` |
| `VID_20261128_112142_780.mp4` | `1fhWot3KkTN_0UbhCHWLRNwC3p8nblcrw` | `source-milareyeslife` | negative: Seafront dance without rope. | 19.066667 | `931adfc28ac45733df896d2dd331a0fea64e1de9cb855ff429e37a47e4d58d11` |
| `VID_20261128_112219_679.mp4` | `1ReKG9rxws_1YM8PaSY7dc1lGQhUGB1fu` | `source-milareyeslife` | negative: Dance arm and footwork without rope. | 18.800000 | `21b51c97119425e92431f489c3192fd4f4b9c6adfb2719393895cd0330c0ebe5` |
| `VID_20261128_112233_079.mp4` | `1LL0OW1oBdujmCtYO50bxqZeSBLvhx_Lj` | `source-milareyeslife` | negative: Outdoor dance steps without rope. | 18.066667 | `3f1fad8a418cc983b42f7e5af63a3614cbc5bf8c24fc36ce539da3f4cfa43c13` |
| `VID_20261128_112307_618.mp4` | `1Yr9CgAfo6hN2lwO6Er9ABAGJrmXAhp0K` | `source-milareyeslife` | negative: Rooftop dance steps without rope. | 18.066667 | `44ded5c02e70ae01009bbccedb0aa5c2b6290f86fdf061dc49da62b0eb5327c1` |
| `VID_20261128_112922_562.mp4` | `1jtvMKlh2sUDujRdoHtoKcaeHk0jWubGt` | `source-house-step-dark-wall` | negative: House-step dance against dark studio wall, without rope; group uses scene context. | 55.300000 | `f6c5569875d1910d678c5b390ea47d4d5f9f3247c0aa960495971a6cd62cdfc2` |
| `VID_20261128_112959_788.mp4` | `1tEEg9kWb1ZurRrVHO3xlLQv79qsJ7bNt` | `source-studio-pink-rope` | negative: Footwork with slack pink rope held in one hand; rope remains on floor. | 27.433333 | `080514ef6071dd5f0df02b93cff6dc6378b0f967340bee81aa57c45167f646fa` |
| `VID_20261129_015000_328.mp4` | `1IiJRh2sOC0RJBBL3JuoOMvsulPI_KncY` | `source-lukas-ncj` | active: Outdoor skipping with rope cycles, including a side-swing transition. | 18.366667 | `9b936209983c90b2d53cef483abb604a807918bdbc1c03233adf0c97b2b83040` |
| `VID_20261129_110110_092.mp4` | `1eM55LgKqTq7F8VekdqeFQK3goxwiCwk7` | `source-lukas-ncj` | active: Outdoor rope skipping with crossed-arm transitions. | 23.300000 | `6a3d48af0f50008169530f1d4e50f51ecdab728d07586aba88931ee6b7ca4c3d` |
| `VID_20261130_024408_620.mp4` | `1GQoh2jF4n70OzPGSbAxm0jxeL6b3vpg-` | `source-ropeyh666` | unknown: Children perform footwork in gym; rope detail is insufficient to confidently label a jump-rope event. | 19.566667 | `6df735d5366faa620c12768469f8990a61802431505dc786cfbb9f2f6b43c85e` |
| `VID_20261130_030410_202.mp4` | `1uVoWuNIf-xTsm4QC62LPmzvhz9UycHov` | `source-zouxovs` | negative: Bent preparation stance with feet planted and slack rope. | 18.433333 | `f0bbfecbb2ebca69f12f193c80a7de4c7228ba94d3f86917bace0984e4707f13` |
| `VID_20261130_030554_864.mp4` | `189mF1IaN73yfVpyKBsmM2wf9C6v3XUsV` | `source-victoriart-17` | negative: Side/release rope manipulation and stepping without a visible pass beneath feet. | 24.666667 | `93dfa86915226bd1ff15f2f5de992db1f0aa7dd1cede0adf440031c8477a4798` |
| `VID_20261130_030647_646.mp4` | `1LRUCOp8YHfV6Fpw3Zl0DjjXq_7aTr9s6` | `source-moejumps` | negative: Footwork while rope hangs from raised hands; no pass beneath feet. | 43.266667 | `49d40e1496600e35c92df0158e7c8b2f66dada206300a5d486e1cdb14588949e` |
| `VID_20261130_030849_399.mp4` | `1I8Df6RWovpkLKCMf24n2T8mUhGxySQqw` | `source-ta-alieva` | negative: Main subject performs footwork with rope gathered in one hand; tutorial inset remains separate imagery. | 29.966667 | `90c065903ccca3a0006d13bfa236d306b71373b7f6abead5fc95f5e286ba4726` |
| `VID_20261130_065845_547.mp4` | `1zxZLL9vnOnQAYh41T6mvUys5TfcRbod-` | `source-robinklaver-nl` | active: Speed skipping in school gym with alternating feet and rope cycles. | 37.800000 | `c4db21356eb2930a0027a8be8779d57dab73beb0c2fde1c602bcaa492e3116b8` |
| `VID_20261130_072347_585.mp4` | `1SQj7XTq5nBkguytCfgsryyCnxwAIXaYU` | `source-maestroworkout` | active: Airborne two-foot rope skipping in gym. | 17.033333 | `7a5ab914f7e333588328a16725223f1cbfc9f756a20cbacd69ebfc9eecec0180` |
| `VID_20261130_110149_139.mp4` | `1eQUmnZuCzSDp-94Md9Df-svxNb_FhQ3z` | `source-mathiasthetics` | active: Rope skipping with turning footwork in brick-wall gym. | 15.700000 | `8a0142e54a809f00e6778f1b362e174f0bc6269b8a974330c934800e8f07033f` |
| `VID_20261130_212622_609.mp4` | `1p-NPC0Jc_-2LgQ1bMyDv9y5RZbVm6Tml` | `source-stevens-jumpness` | active: Competition speed skipping with alternating feet and rope cycles. | 14.133333 | `3ff6b156dbf60fa783c8e1001e0f1a0c9d144d65da123e6e2c918583111021c5` |
| `VID_20261201_100602_853.mp4` | `1aCXSYx00LZzurJ8SgYONfGMp2H5x6Af5` | `source-stevens-jumpness` | active: Low-amplitude speed skipping with visible rope rotation and repeated foot lifts. | 24.833333 | `910c43ce827adb87237c4fc3b88c0aa3826b65c9df606e84354e53bd75bd157b` |

Final mining regeneration used the unchanged Studio model and 0.54 threshold:
54 raw candidates across 73 negative intervals, with 43 baseline gate passes
and one interval without cached frames. Annotation validation and all five mining
tests passed. Tests used the temporary environment outside the repository and
`PYTHONPATH=training/vm_pipeline` for the existing script imports.
