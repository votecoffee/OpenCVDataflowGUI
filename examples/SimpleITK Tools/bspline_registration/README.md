# Recover a local MRI deformation

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug
or Balanced. A [synthetic displacement field](known_displacement.mha)
warps the MRI and expert labels with a smooth, spatially varying shift.
The vector field was generated from sinusoids on the original physical
grid and contains no image intensities.

The isolated B-spline block fits only the MRI intensities, using a
three-interval cubic mesh and two image resolutions. It outputs a
fixed-to-moving displacement field, which the separate label resampler
uses with nearest-neighbor interpolation. Expert-label 1 Dice rose from
**0.760** before alignment to **0.950** after alignment. At four sampled
physical points, applying the fitted and known fields in sequence
returned each point to within **0.60 mm** of its starting position.
[B-spline registration settings](../../../docs/simpleitk.md#register-local-medical-deformation-with-b-splines).

The original MRI and expert annotation are from Medical Segmentation
Decathlon Task04 Hippocampus, Vanderbilt University Medical Center and
the MSD contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
