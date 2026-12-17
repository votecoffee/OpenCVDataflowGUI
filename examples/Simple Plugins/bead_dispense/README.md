# SimpleBeadDispense examples

- [Level dogleg bead](level_dogleg/README.md)
- [Inclined perimeter bead](inclined_perimeter/README.md)

Both projects use generated inputs and run offline.
## Review a saved MoveIt plan

1. Open the [level dogleg](level_dogleg/project.json) or
   [inclined perimeter](inclined_perimeter/project.json) and click **Run once**
   in the **Debug** profile. The block computes the nominal path and flow.
2. Select the bead block and open **Review saved MoveIt plan…** from **Results**.
   Click **Open plan and recipe…**. Select the saved plan receipt followed by
   the original [dogleg recipe](level_dogleg/recipe.json) or
   [perimeter recipe](inclined_perimeter/recipe.json).
3. Select a phase in the table to isolate its recorded geometry in Flyaround.
   A checked plan includes the **Retimed speed and flow** tab. A rejected
   plan shows the recorded completion fraction and any retained requested
   line, with its flow tab disabled.
4. Click **Export review…** to save the original recipe and receipt bytes,
   the Flyaround cloud, and the available flow timeline.

The receipt must match the original recipe bytes and the completed nominal
layout. The example projects provide the layout and recipe. The reviewer
uses a separate plan-only receipt and can open it offline. The retained
qualification receipts come from simulation.

The offscreen regression covers both public layouts with generated review
controls. To also replay the retained checked and blocked dogleg simulation
receipts, set `OPENCV_DATAFLOW_BEAD_REVIEW_RECORDS` to their parent folder
containing `checked_dogleg` and `blocked_dogleg` before running the test.

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
python -m pytest tests/test_bead_dispense_bundled_review.py
```
