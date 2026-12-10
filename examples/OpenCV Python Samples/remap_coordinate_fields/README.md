# Remap with four coordinate fields

Open [remap_coordinate_fields.json](remap_coordinate_fields.json) in OpenCVDataflowGUI.

Run once to inspect four parallel outputs. **Center zoom** uses the tutorial's strict center bounds and half-pixel offsets. Outside its center, both maps sample source pixel (0, 0). The other branches reverse rows, columns, or both.

The reversals deliberately use height − y and width − x. The first row or column that samples outside the input gets a zero border. All four branches use linear interpolation. The original tutorial cycles through the views. This graph makes all four available together for comparison.

The six bundled float32 TIFF planes contain destination-to-source coordinates in pixels. Identity and reverse planes are shared across branches. All inputs use the same fixed replay ticket. A replacement image should retain the 480 × 320 grid or use regenerated coordinate planes.

To regenerate the maps, let `x, y` be the destination column and row and
`W, H` the image width and height. Store each distinct coordinate plane in a
single-channel, 32-bit float TIFF.

| View | Source X | Source Y |
| --- | --- | --- |
| Center zoom, inside `W/4 < x < 3W/4` and `H/4 < y < 3H/4` | `2(x − W/4) + 0.5` | `2(y − H/4) + 0.5` |
| Center zoom, outside that rectangle | `0` | `0` |
| Reverse rows | `x` | `H − y` |
| Reverse columns | `W − x` | `y` |
| Reverse both axes | `W − x` | `H − y` |

Adapted from [OpenCV's Remap_Demo.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ImgTrans/remap/Remap_Demo.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement photograph comes from the [VisA PCB photo source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
