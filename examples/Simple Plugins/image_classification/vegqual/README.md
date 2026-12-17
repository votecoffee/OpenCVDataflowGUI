# VegQual produce classifier

This saved DataflowGUI project classifies whole crops of individual vegetables
into the publisher's four selected classes. Open [Surface texture](project.json)
or [Color and layout](color_and_layout.json), select
**SimpleClassify**, and click **Train image classifier…** to inspect the
filmstrips and validation report. Use **Run once** to step through the separate
test sequence. The saved model and all example crops are included.

Both recipes used the same split with OpenCV 5. They share the image files
and store their models in separate revision folders.

| Profile | Validation balanced accuracy | Correct test predictions |
| --- | ---: | ---: |
| Color and layout | 70% | 8 / 16 |
| Surface texture | 95% | 10 / 16 |

The validation set has 20 crops. The separate test set has 16 crops. Use
**Misclassified held-out images** in the trainer to inspect the validation
mistake, then step through the test images in the saved graph.

| Publisher label | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| fresh_potato | 24 | 5 | 4 |
| defected_Potato | 24 | 5 | 4 |
| fresh_capsicum | 24 | 5 | 4 |
| defected_capsicum | 24 | 5 | 4 |

Run from the DataflowGUI repository root.

```powershell
opencv-dataflow-run "examples/Simple Plugins/image_classification/vegqual/project.json" --all-images
opencv-dataflow-run "examples/Simple Plugins/image_classification/vegqual/color_and_layout.json" --all-images
```

[Dataset attribution and ground truth](SOURCES.md)

## Flag ambiguous classifications

Open [Surface texture with score limits](surface_texture_score_limits.json) or
[Color and layout with score limits](color_and_layout_score_limits.json) in
OpenCVDataflowGUI. Use **Run once** to step through the 16 test crops. Select the
classifier to see the assessment in the result filmstrip and open **Review
completed classification…** for the recorded scores and decision.

Both limits are inclusive. The example flags a winner score below 50% or
confusion above 75%. The boolean `meets_score_limits` is exposed alongside the
winner and every class score. A flagged frame is a normal inspection failure
and its score outputs remain available for review.

| Profile | Meets limits | Flagged for review | Correct among results that met limits |
| --- | ---: | ---: | ---: |
| Surface texture | 5 of 16 | 11 of 16 | 3 of 5 |
| Color and layout | 9 of 16 | 7 of 16 | 5 of 9 |

These illustrative limits flag some correct predictions and allow some
incorrect ones. Compare each prediction against the
[publisher's labels](ground_truth.json) when evaluating thresholds.
Both projects reuse the original models, frames and
[CC BY 4.0 dataset attribution](SOURCES.md).

## Compare completed frames

Run in **Debug** and open **Review completed classification…** from the
block's Results tab. The title identifies the frozen input ticket. Run once
again and click **Capture latest completed run**. In **Captures**, select a
reference and compare changes in class scores, the winning gap and confusion.
The ticket and input hash identify each retained crop.

Open **Score limits** to try a minimum winner score and maximum confusion
against the retained captures. These preview settings leave the applied
inspection unchanged. The limits export includes the full input ticket for
each crop. **Export frozen review…** saves the exact consumed image, executed
recipe bytes, and score evidence for the selected capture.

The current bundled classifier and both recipe profiles have automated
offscreen checks for this workflow, including Save As and replay. Lean
executions omit new completed-review captures. Earlier frozen captures stay
available in the popup.
