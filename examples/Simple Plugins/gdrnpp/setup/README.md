# SimpleGDRNPP: setup

Open [project.json](project.json) to configure the retained-reference preview.
The app loads SimpleGDRNPP automatically. Before clicking **Run once**, choose the
verified model folder and isolated Python worker under **Setup / Runtime**.
Follow the [GDRNPP runtime guide](../../../../docs/simple-pose-runtimes.md#gdrnpp).

| Project | Entry point |
| --- | --- |
| icp project | [icp_project.json](icp_project.json) |
| project | [project.json](project.json) |

Saved-result review projects run offline. Actual inference requires the configured
external worker and model weights; opening a project does not start them.

Original source, model and qualification notes are retained in the
[tool guide](../dev/README.md). Attribution also remains in the project comment blocks.
