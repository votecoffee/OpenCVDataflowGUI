# WISDOM bin picking on new captures

Run either graph to compare suction planning on measured depth components
before and after **Split touching components**. Both branches receive the
same measured depth, use the same sealed bin and cup recipe, and check
the measured floor against the teaching. Publisher masks are used for
the offline measurements in this folder.

| Capture | What to look for |
| --- | --- |
| [Frame 123](split_touching_frame123.json) · [Comparison](assets/component_split/frame123_comparison.png) | Separating a touching component increases the number of matched parts from two to three. The first suction contact stays fixed and the eligible contact count rises from six to seven. |
| [Frame 274](split_touching_frame274.json) · [Comparison](assets/component_split/frame274_comparison.png) | In a six-part pile, two depth components align with publisher parts after splitting. The first suction contact stays fixed and eligible contacts fall from six to three. |

Open **core_mask** on the splitter for the interior regions used to
split a label. Inspect **overlay** and **graphics** on either picker for
the camera view and Flyaround. The splitter's report maps each original
label to its resulting labels. The picker report retains the original
per-contact and clearance evidence.

The same released settings were evaluated on 15 captures selected from
the publisher test split before replay. None was used to choose the
split settings. Three failed the taught-floor check. Across the other
12 captures, one-to-one mask matches at IoU ≥ 0.5 increased from **20 to
27 of 54 labeled parts**. Eligible contacts decreased from **44 to 37**.
The exact first contact was preserved in the ten captures that yielded
a pick. These two examples were selected after the benchmark to show
different effects on eligible alternatives.

[Full holdout receipt](holdout-cohort.json)
· [Selection and source hashes](holdout-source-identity.json)
· [Portable project file hashes](split-holdout-sha256.json)
· [Dataset attribution](ATTRIBUTION.md)
