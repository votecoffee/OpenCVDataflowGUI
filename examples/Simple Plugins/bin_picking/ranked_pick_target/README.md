# Verify the selected bin pick target

Both projects take two eligible contact ranks from one completed suction
plan. Open the **Select bin pick target** blocks and use **Results → overlay**
to see each measured footprint. On the comparison blocks, **overlay** shows
where depth was retained or fell and **graphics** opens the native Flyaround.
Review the candidate ID, rank, instance and measured pixels in **pick_report**.

| Project | What to inspect | Expected result |
| --- | --- | --- |
| [Verify fallback removal](verify_fallback_removal.json) | Generated overhead depth before and after removing the second-ranked part | Rank 1, instance 1, retains height on 7,920 pixels. Rank 2, instance 2, shows lower depth on 7,650 pixels. |
| [WISDOM ranked targets](wisdom_ranked_targets.json) | Two measured instance footprints in real clutter, with the same scan fed to both capture inputs | Rank 1 selects instance 6 and rank 2 selects instance 3. Both report retained height. |

To reuse the wiring, expose **target_labels** on the planner. Connect it
with **report** to the selector. These examples set ranks in the inspector.
A caller can instead wire an integer rank from the same plan, with 0 for
no selection. Connect both **target_mask** and **pick_report** to the
comparison block. An unavailable rank leaves the comparison waiting for a
target.

The generated example supplies a controlled removal. The real example
repeats a single recorded capture to test the measured footprint handoff.
See [data attribution](ATTRIBUTION.md) and the saved results in
`ranked-target-study.json`.

![Selected footprints and paired depth results](assets/verify_fallback_removal_review.png)
