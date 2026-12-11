# Register and score medical labels

Open [registration_batch.json](registration_batch.json) and run it once
to inspect the bundled T1/FLAIR case. Double-click **Register and score
medical labels** to see the fit, nearest-neighbor label replay, and Dice
inspection. The recovered label 2 Dice is approximately **0.704**.
Double-click the filmstrip result to inspect the recovered label overlay.

![Aligned FLAIR slice with the recovered label 2 overlay in amber](registration-preview.png)

## Import the ToolBlock

Use **ToolBlocks → Import ToolBlock…** to add
[register_and_score.toolblock.json](register_and_score.toolblock.json)
to your own project. Connect these inputs from medical-image blocks:

| Input | Required data |
| --- | --- |
| `fixed` | 2D or 3D fixed intensity image defining the output grid |
| `moving` | Moving intensity image to align |
| `moving_labels` | Discrete labels on the moving image grid |
| `reference_labels` | Independent reference labels on the fixed grid |
| `fixed_mask`, `moving_mask` | Optional metric masks on their respective grids. Expose them if needed. |

Set **Metric**, **Sampling fraction**, **Iterations**, **Worker threads**,
**Label**, and **Minimum Dice** on the ToolBlock. The results include the
aligned image and labels, physical translation, verified transform record,
and overlap metrics. The Dice gate determines the inspection result.
An intensity-fit or grid error is reported by the corresponding child
tool. Image readers, filenames, and any benchmark perturbation are
configured in the parent project.

## Run paired cases headlessly

From the repository root, use the application's Python environment:

```powershell
python "examples/SimpleITK Tools/registration_toolblock/run_cases.py" --profile lean --report medical-batch.json
```

The script processes [cases.json](cases.json) in order. Pass another
manifest as the first argument to replay up to 64 3D cases. Each row
supplies a unique case ID and all four medical files. Paths are relative
to the manifest or absolute. Optional `settings` override promoted
parameters per case. Use `shift_xyz` to inject the same synthetic
physical shift into the moving image and labels. Omit it for identity
sampling.

Each row runs in a fresh copy of the saved graph and uses its case ID
as the ticket. The JSON report contains per-case status, fit offset,
transform revision and any emitted metrics or failure reasons. A failed
Dice gate or image-read error still allows later cases to run. The
command exits with code 1 if any case fails or errors. Use a new filename
with `--report` to save the same JSON that is printed to standard output. The starter
project can also be copied with Save As and passed via `--project`.

| Bundled case | Minimum Dice | Measured Dice |
| --- | ---: | ---: |
| P40 baseline T1/FLAIR | 0.65 | 0.704 |
| P40 baseline and follow-up T1 | 0.85 | 0.916 |

The bundled cases reuse cropped PROTEAS images and reference annotations
by Dimitra Flouri and the PROTEAS contributors, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The preview is an enlarged, windowed slice of the recovered FLAIR
image with its aligned label tinted in amber. The two cases use
publisher-aligned scans with a known injected shift.
[Benchmark design, attribution, and source hashes](../proteas_benchmark/README.md).
