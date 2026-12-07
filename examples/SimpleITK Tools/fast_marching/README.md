# Trace arrival times from an MRI seed

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. The threshold maps MRI intensities from 40 through 44 to unit
speed and uses zero everywhere else. The seed is native voxel
`[18, 37, 11]`, converted to physical coordinates by the preceding block.

- **Propagate from the seed** shows the arrival-time map. The seed has
  time 0 and `-1` marks samples outside the reached region. The default stop
  time of 8 reaches **142 voxels**.
- **Overlay reached voxels on the MRI** shows the intersection of the reached
  mask with the plane through the seed in amber.

Change **Stop time** to explore how the region expands within the intensity
band. The band demonstrates a speed map derived from an image.
[Fast-marching ports and settings](../../../docs/simpleitk.md#measure-front-arrival-with-fast-marching).

The original MRI is from Medical Segmentation Decathlon Task04 Hippocampus,
Vanderbilt University Medical Center and the MSD contributors, under CC BY-SA
4.0. [Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
