# Compare pallet occupancy from two scans

Open [the project](project.json) in a build with the bundled SimplePalletizer.
The project is set to **Debug**, with **Observe scene** enabled.

1. Click **Run once**. Select **Review pallet occupancy**, then open **Results**
   and click **Review observed occupancy…**.
2. Click **Pin as baseline**. Click **Run once** again to replay the second scan.
   The review keeps displaying the first run until you click **Capture latest
   completed run**.
3. Click **Compare with baseline…**. Enable **Show only observed gains and
   losses** to display the two conclusive changes. Select either row to
   highlight the slot in Flyaround.
4. Click **Export comparison…** to save the per-slot evidence, completed run
   IDs, and selected slot in a JSON report alongside a colored PLY.

| Slot | What the second scan shows |
| --- | --- |
| C01 | Carton-height surface appears at the first planned slot. |
| C02 | The deck becomes visible where the first scan showed a carton-height surface. |
| C03 | The carton-height surface remains visible. |
| C04 | Missing returns leave the state unknown. |
| C05 | The declared block stays in effect even though the deck is visible. |

Close and reopen the project to replay from the first scan. Keep the
[sequence manifest](assets/sequence.json) and both PLY files together when
moving the example. Save As keeps the link to that sequence.

The inputs are original generated point clouds with one return per cell in
a 6 × 6 grid across the inner 80% of each visible slot. Deck and carton-top
returns are at 0 and 150 mm. The comparison documents visible surfaces
in the taught frame. Carton identity and robot transfer are outside the scope of these scans.

[MIT license](LICENSE).
