# Replay BOLD fMRI time frames

Open [bold_time_replay.json](bold_time_replay.json) and choose **Run All**.
**Read alternate frames from the excerpt** uses a stride of two. It emits
excerpt indices **0** and **2**, at **24 s** and **28 s** in the source run,
with a filename ticket per frame. Double-click the filmstrip entries to
inspect the same plane in both 3D volumes using the shared 0–1150 display
window. Each frame is
32 × 24 × 10 voxels with spacing **3.125 × 3.125 × 4 mm**.

![Center slices at 24 s on the left and 28 s on the right](bold-frame-comparison.png)

```powershell
opencv-dataflow-api run "examples/SimpleITK Tools/fmri_time_frames/bold_time_replay.json" --all-images --summary --report bold-frame-report.json
```

## Attribution and crop

The dataset is the *Balloon Analog Risk-taking Task* by Tom Schonberg and
contributors, distributed by OpenNeuro under CC0. The original OpenfMRI
release used PDDL 1.0. The authors request credit to the OpenfMRI project
and NSF grant OCI-1131441. [Dataset release](https://doi.org/10.18112/openneuro.ds000001.v1.0.0) ·
[Dataset license metadata](https://github.com/OpenNeuroDatasets/ds000001/blob/master/dataset_description.json) ·
[Study](https://doi.org/10.3389/fnins.2012.00080).

The excerpt comes from `sub-01/func/sub-01_task-balloonanalogrisktask_run-01_bold.nii.gz`.
It starts at zero-based XYZT index **[16, 16, 10, 12]** and takes
**[32, 24, 10, 4]** samples. It preserves signed 16-bit intensities,
the acquired spatial orientation and the 2 s repetition time. It
omits unrelated run-level NIfTI header tags and stores the voxels in
uncompressed MetaImage. [Source image](https://s3.amazonaws.com/openneuro.org/ds000001/sub-01/func/sub-01_task-balloonanalogrisktask_run-01_bold.nii.gz) ·
[Repetition time metadata](https://github.com/OpenNeuroDatasets/ds000001/blob/master/task-balloonanalogrisktask_bold.json).

| File | SHA-256 |
| --- | --- |
| Source NIfTI | `59de83eccb6e2a14b2ba862269537ab6bf95dff9fe7164bc0a0bd20bb3f83519` |
| Bundled MetaImage excerpt | `3ff20f0767256950ac1764cd08945b423e3772edc6f7683a839cfb70323a9408` |
