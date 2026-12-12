# Search for contacts on more than one part

Run either project to compare three searches on the same measured WISDOM depth, split part labels and sealed 64-proposal recipe. **First pass with any eligible contact** may stop after 16 proposals. **First pass with two eligible parts** counts distinct labels after overlap suppression and finishes the full search when it has fewer than two. The full-budget branch provides a reference.

| Project | What to look for |
| --- | --- |
| [Frame 123](staged_parts_frame123.json) · [Camera comparison](assets/staged_parts_frame123.png) | Both staged branches stop at 16 proposals with eligible contacts on two parts. Full search evaluates 64 proposals and reaches a third part. All three use the same first contact. |
| [Frame 166](staged_parts_frame166.json) · [Camera comparison](assets/staged_parts_frame166.png) | The any-contact branch stops at 16 proposals with one eligible part. The two-part branch evaluates 48 more proposals and finds a contact on the second part. Its output matches the full search. |

Open **overlay** for numbered contacts, **graphics** for the cup and swept tool in Flyaround, and **report → staged_search** for the evaluated proposals and distinct-part counts. A missed goal describes search coverage. Eligible contacts remain available after fallback. The result uses measured depth and sampled clearance. Check a new capture after a successful pick.

The fixed publisher test cohort contains 15 captures. Three hold before search on floor disagreement. Across the 12 calibrated captures, the compared configurations yielded the following totals.

| Search | Evaluated proposals | Labeled parts with eligible contacts |
| --- | ---: | ---: |
| Full recipe | 768 | 17 |
| Stop on any eligible contact | 480 | 11 |
| Stop on two eligible parts | 720 | 16 |

The ten pickable captures all keep the exact first contact with either staged setting. Counts sum part labels within each capture. The selected examples are two cases from this same replay. Publisher masks enter only the offline comparison, and the projects contain recorded images and geometry only.

[Dataset attribution](ATTRIBUTION.md) · [Full cohort results](staged-part-cohort.json) · [Publisher member hashes](publisher-source-identity.json) · [Project and asset hashes](staged-part-sha256.json)
