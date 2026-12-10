# Hit-or-miss with a ternary kernel

Open [the saved project](hit_or_miss_kernel.json) and run once. The
8 × 8 binary input has one match, at **(2, 6)** in zero-based `[x,y]`
coordinates. **Input enlarged 50×** and **Matches enlarged 50×** use
nearest-neighbor scaling so each original pixel is easy to see. The
match block emits the original-size mask, coordinates, and count.

Open **Edit kernel** on **Match a cross around a dark center** to inspect
or edit the pattern. The four neighbors use `1` for required foreground,
the center uses `-1` for required background, and the corners use `0`
to ignore those pixels. **Native border** uses OpenCV's boundary behavior
from the tutorial. Select **Full kernel** to keep only centers whose full
kernel footprint lies inside the image.

The binary fixture and kernel reproduce the
[OpenCV hit-or-miss sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/HitMiss/hit_miss.py) under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
