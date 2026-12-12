# Rank suction alternatives across different parts

Run either saved graph to compare the **SimpleBinPicking** shortlist on measured depth in a cluttered tote. The two picker blocks share the same label image, 64-proposal recipe, floor check, candidate evaluation and overlap suppression. **Offer distinct parts first** moves the first eligible contact on each label ahead of repeated contacts. The first TCP and all eligible contacts are identical between branches.

| Project | What the result shows |
| --- | --- |
| [Frame 231](ranked_alternatives_frame231.json) · [Camera comparison](assets/ranked_alternatives_frame231.png) | Both branches have eight eligible contacts. Height and fit offer three contacts on the same object first. Distinct-first offers contacts on three different objects in the first three slots. |
| [Frame 274](ranked_alternatives_frame274.json) · [Camera comparison](assets/ranked_alternatives_frame274.png) | All three eligible contacts lie on one part, so both branches return the same order. |

Open each picker's **overlay** to see the numbered contacts and **graphics** to inspect the measured points, grip pose and swept envelope in Flyaround. The **picks** output provides the exact order. Review the result before attempting another contact, and reacquire depth after a successful pick.

These projects use measured WISDOM captures. In the fixed 15-capture replay, three frames held on floor tolerance and two had zero eligible contacts after passing the floor check. Across the ten pickable frames, the sum of distinct publisher parts in the first two slots rose from 11 to 15. In the first three it rose from 11 to 17, with gains in four frames. The first contact was identical in every pickable frame. The graphs run with measured depth and color. Publisher masks contribute to the offline comparison only. The projects compare geometric ordering and contain no robot connection.

[Attribution](ATTRIBUTION.md) · [Full comparison](ranking-cohort.json) · [Publisher member hashes](publisher-source-identity.json) · [Saved graph and asset hashes](ranked-alternative-sha256.json)
