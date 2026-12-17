# SimpleFoundationPose examples

Open a project below with **File → Open**, then use **Run once**. The app loads
the required Simple Plugin automatically. Each listed folder contains runnable
project JSON files directly; testing and development material is in `dev`.

| Example folder | Start here |
| --- | --- |
| [held_out_frame13](<held_out_frame13/README.md>) | [review_project.json](<held_out_frame13/review_project.json>) |
| [wrong_object](<wrong_object/README.md>) | [review_project.json](<wrong_object/review_project.json>) |

**Inference setup:** select the isolated worker and verified weights once in the
block's setup popup. These machine-local choices persist across projects; see
[pose runtime setup](../../../docs/simple-pose-runtimes.md). Use `run_project.json`
for actual inference or `review_project.json` for file-only recorded results.

Open **Set up object…** to review the CAD and RGB-D reference, inspect mask/depth
support or check the worker and weights. [Setup walkthrough and replay](dev/training_workflow/README.md).

## Review a completed score cohort

Open [Held-out frame 13](held_out_frame13/run_project.json) or
[Wrong object](wrong_object/run_project.json). In the **Debug** run profile,
click **Run once**, select **SimpleFoundationPose**, and open **Review
completed poses and score cohort…** from **Results**. Click **Capture latest
completed run**.

Each project supplies a recorded instance mask and two prior network proposals.
Both runs score two refined hypotheses and reject both on measured-depth fit.
Select a row to see its stored sample flags, depth residuals, and native
fly-around. **Complete score cohort** shows the raw logits in the context
of that run. Their scale depends on the cohort.

**Export frozen evidence…** saves the executed recipe, captured RGB-D, mask,
camera and prior poses, the complete ranked report, fit samples, and the
original emitted graphics. Browsing and export also work on the private
capture after the worker exits.

The opt-in desktop regression replays both projects. Set
`SIMPLE_FOUNDATION_POSE_PYTHON` and `SIMPLE_FOUNDATION_POSE_MODELS` to the
installed worker and verified external weights described in the
[runtime guide](../../../docs/simple-pose-runtimes.md#foundationpose).
Run from the repository root.

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
$env:OPENCV_DATAFLOW_TEST_FOUNDATION_POSE = '1'
python -m pytest tests/test_foundation_pose_bundled_review.py
```

[Detailed setup, sources and limitations](dev/README.md) ·
[Development and verification files](dev/)
