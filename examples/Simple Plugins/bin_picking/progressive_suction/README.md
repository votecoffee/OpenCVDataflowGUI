# Recheck eligible parts during suction fallback

Compare three searches on the same measured WISDOM depth and split labels. All use the same sealed 64-proposal recipe and overlap suppression. Both staged searches use a 16-proposal first pass with a goal of two eligible parts. **Recheck for two eligible parts during fallback** checks the same ordered search in batches and stops as soon as a checked shortlist meets the goal.

| Project | What to look for |
| --- | --- |
| [Frame 295](progressive_suction_frame295.json) · [Camera comparison](assets/progressive_suction_frame295.png) | The first pass finds one eligible part. At the first fallback checkpoint, eight more proposals bring in a second. The rechecked search stops at 24 proposals. Both 64-proposal comparisons reach the same two parts and select the same first contact. |
| [Frame 210](progressive_suction_frame210.json) · [Camera comparison](assets/progressive_suction_frame210.png) | The first pass finds no eligible part. Both fallback modes search all 64 proposals. One part has an eligible contact at the end and the two-part goal remains unmet. |

Use each picker's **overlay** to see ranked contacts and **graphics** for the tool, clearance and measured evidence in Flyaround. Inspect **report → staged_search → fallback_coverage_checks** for each checkpoint's proposal and eligible-part count.

Across the fixed 15-capture replay, three captures held on floor disagreement. Among the other twelve, rechecking used 602 proposals versus 720 for the fixed fallback and reached the same 16 publisher parts. The full search used 768 proposals and reached 17 parts. All ten pickable scenes retained the same first contact across the three modes. Four scenes used fewer proposals because of the fallback checks. The published cases were selected after the cohort replay. Publisher masks contribute to the offline comparison. The saved projects process measured depth and registered color.

[Dataset attribution](ATTRIBUTION.md) · [Full cohort results](progressive-suction-cohort.json) · [Publisher member hashes](publisher-source-identity.json) · [Project and asset hashes](progressive-suction-sha256.json)
