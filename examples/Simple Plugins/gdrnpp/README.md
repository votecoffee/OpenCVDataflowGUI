# SimpleGDRNPP examples

Open a project below with **File → Open**, then use **Run once**. The app loads
the required Simple Plugin automatically. Each listed folder contains runnable
project JSON files directly; testing and development material is in `dev`.

| Example folder | Start here |
| --- | --- |
| [accepted_parts](<accepted_parts/README.md>) | [review_project.json](<accepted_parts/review_project.json>) |
| [live_review](<live_review/README.md>) | [review_project.json](<live_review/review_project.json>) |
| [rejected_part](<rejected_part/README.md>) | [review_project.json](<rejected_part/review_project.json>) |
| [setup](<setup/README.md>) | [project.json](<setup/project.json>) |

**Inference setup:** select the isolated worker and verified weights once in the
block's setup popup. These machine-local choices persist across projects; see
[pose runtime setup](../../../docs/simple-pose-runtimes.md). Use `run_project.json`
for actual inference or `review_project.json` for file-only recorded results.

Open **Set up trained object…** to inspect the reference, validate instance
rectangles and check the pinned checkpoint. [Setup walkthrough and replay](dev/training_workflow/README.md).

## Review each completed proposal

Open [Accepted parts](accepted_parts/run_project.json) or
[Rejected part](rejected_part/run_project.json). In the **Debug** run profile,
click **Run once**, select **SimpleGDRNPP**, and open **Review completed poses
and depth support…** from **Results**. Click **Capture latest completed run**.

Accepted parts shows five proposals and one retained pose. Rejected part
shows its single rejected proposal with no pose output. Select any proposal
to see the recorded depth-fit evidence. The evidence filter selects stored
samples by flag, and the native fly-around shows the corresponding geometry.
The capture stays frozen across later runs until you capture again.

**Export frozen evidence…** writes the executed recipe, source arrays,
sample flags, and original emitted graphics. Once captured, browsing and
export use the private copy and can continue after the inference worker exits.

The opt-in Windows regression uses both published projects and the pinned
worker. With the same isolated interpreter and checkpoint described in the
[runtime guide](../../../docs/simple-pose-runtimes.md#gdrnpp), set
`SIMPLE_GDRNPP_PYTHON` and `SIMPLE_GDRNPP_MODELS`, then run from the repository root.

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
$env:OPENCV_DATAFLOW_TEST_GDRNPP = '1'
python -m pytest tests/test_gdrnpp_bundled_review.py
```

[Detailed setup, sources and limitations](dev/README.md) ·
[Development and verification files](dev/)
