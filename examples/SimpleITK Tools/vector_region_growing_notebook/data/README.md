# SPL-PNL Brain Atlas crop

Derived from the public SPL-PNL Brain Atlas from the Surgical Planning
Laboratory and Psychiatry Neuroimaging Laboratory at Brigham and Women's
Hospital, and the atlas contributors. The source volumes are identified in the
[pinned SimpleITK Notebooks data manifest](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/Data/manifest.json)
under `nac-hncma-atlas2013-Slicer4Version/Data/`.
[Source and contributor notes](https://nac.spl.harvard.edu/center-infrastructure-core).

The three MHA files are **modified excerpts**. T1 and T2 retain the source
Float32 samples and the physical axes of the same ROI, at zero-based XYZ
`[108, 116, 76]` with size `[49, 53, 41]`. Atlas labels were resampled once
to that grid using the identity physical transform and nearest-neighbor
interpolation. This does not change the label IDs. The MHA headers keep the
calibrated grid. Source header dictionaries were omitted.

| Original | SHA-512 from the pinned manifest |
| --- | --- |
| A1_grayT1.nrrd | `efabe7530747723c2539e507ec9deef9a83ab5de88e9b671ced94ea8c982e71619351daed84dcf64b62617d5808025abe3e57f94c48da2c84070f79a86c405dd` |
| A1_grayT2.nrrd | `5ed38ae30b6824d8d51690b37c8b5caadf07c860eac1d0f4e714bebafd108ffb744b80f31a35749ed71fd574ebdca97a81e68c551d3c1948c2f102bb39b692ee` |
| hncma-atlas.nrrd | `968e3a05df5e5c21d7f7ac4e75e04405696a30f2f80b1ced0f538ebc57af9f9229449095c221a9274d16dc9599632175ba16125519264940884184bbcac867eb` |

| Excerpt | SHA-256 |
| --- | --- |
| atlas_t1_crop.mha | `c92e9f90943070161e47af9e5e3a74cad87a911ec7239857829569fdaca4e20c` |
| atlas_t2_crop.mha | `f077f3c22d6ebdd91a1e12bfa5b27c8cee13f85a84cbe8ef440cec4dd5877785` |
| atlas_labels_crop.mha | `6785386ccbdcb225e6062e751a5f5374739f55b24d724206c707a23d1fb6c9d9` |

The Atlas data terms travel with the excerpts in [LICENSE.txt](LICENSE.txt).
The notice includes the [pinned 3D Slicer license](https://github.com/Slicer/Slicer/blob/6705de6b63a3431c938e43155a69ce2f829f809d/License.txt).
