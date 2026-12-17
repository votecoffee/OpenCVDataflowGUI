# Route cold-rolled steel defects by class

An upstream inspection has already flagged a crop of the steel strip. Use
SimpleClassify to assign a defect category for review. The seven taught classes
are inclusion, dent, oil spot, pit, punching, linear scratch and macular
discoloration. These examples use real camera images from CR7-DET.

Open [Surface texture](project.json) or
[Color and layout](color_and_layout.json). Run once to advance through the
42 test images. The result thumbnail shows the crop, ranked class scores and
confusion. Open **Train image classifier…** to see the retained class filmstrips
and validation report. Both profiles share the training, validation and test
assignments. Compare the test predictions with the [publisher labels](ground_truth.json)
and [evaluation](evaluation.json).

| Saved profile | Correct test classifications |
| --- | ---: |
| Surface texture | 27 of 42 |
| Color and layout | 30 of 42 |

Both profiles correctly identify one of six pit images. The evaluation
retains the wrong labels and their scores so an operator can inspect them.

![Three held-out steel defect crops with publisher annotations, winning and runner-up scores, and confusion for both profiles](result_views/steel-case-reviews.png)

[Open the three-case review](result_views/steel-case-reviews.png). Color and
layout correctly identifies this inclusion, Surface texture correctly identifies
this scratch, and both profiles misclassify the pictured pit. Confusion is the
runner-up score divided by the winning score, expressed as a percentage. The
gallery uses publisher truth for its Correct and Misclassified labels.

[Open the full test confusion matrices](result_views/steel-class-counts.png).
Each row contains six test images from one publisher class.
[Rebuild the previews](../../dev/README.md#rebuild-the-pcb-and-steel-result-previews).

The published defect annotations all agree within each selected frame. Images
keep the original JPEG bytes. Each class has 18 training, six validation and
six test images. Groups of ten consecutive source numbers stay in one split.
The publisher does not identify physical strips or production runs. This example
classifies flagged defects and has no good-surface class.

## Send disagreements for review

Open [agreement_routing.json](agreement_routing.json) and choose **Run all**.
Both saved models evaluate each real crop. **Require the same defect label**
compares their winning labels on the same ticket. **Case 1** emits the crop
when they agree, and **Default** emits the crop for manual review when they
disagree. The verifier's **Matches** output contains the agreed label.
The filmstrip border shows the routing decision.

| Route | Crops | Correct label among automatic routes |
| --- | ---: | ---: |
| Automatic, both profiles agree | 27 of 42 | 25 of 27 |
| Manual review, profiles disagree | 15 of 42 | — |

Run once to inspect an individual crop. The two model results retain their
ranked scores. Publisher labels are used for retrospective scoring and are
never wired into the replay. The two incorrect automatic routes are
`images/test/pit/06.jpg` (both predict macular discoloration) and
`images/test/linear_scratch/06.jpg` (both predict inclusion). The pair sends
four of the six pits to review and correctly routes one. The green border
indicates an agreement decision; a correct classification still needs
independent validation.

[Rebuild the agreement graph](build_agreement_routing.py) from the two saved
projects. This reuses their trained models and does not teach on the test set.

## Attribution

**CR7-DET v1**, Shengquan Jiang and Xiaoyu Wang, Zenodo, 2024.
Original camera images and YOLO labels are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The table records
the original member paths, label IDs and file hashes. The gallery scales selected
photos for display and draws the publisher's annotation boxes.
[Dataset and license](https://doi.org/10.5281/zenodo.14264153)
