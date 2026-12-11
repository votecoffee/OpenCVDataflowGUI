# High dynamic range imaging

Open [the project](hdr_imaging.json) and click **Run All**. The image source
replays four aligned exposures from shortest to longest. The processing
branches run when the batch holds all four frames.

| Exposure | File |
| --- | --- |
| 8 ms | [08ms.png](assets/08ms.png) |
| 32 ms | [32ms.png](assets/32ms.png) |
| 128 ms | [128ms.png](assets/128ms.png) |
| 512 ms | [512ms.png](assets/512ms.png) |

Inspect these blocks in **Results**:

- **Fit the camera response** estimates 256 response values per color channel.
- **Recover float32 radiance** combines the fitted response, exposure times,
  and image stack into a relative radiance image. **Info** reports its minimum
  and maximum. The on-screen preview uses display scaling.
- **Drago display image** maps radiance to an 8-bit image with display gamma 2.2.
- **Mertens fused display image** blends the bracket directly. It uses the input
  images' detail and contrast without estimating scene radiance.

Compare the faint pattern on the left in the short exposure and the clipped
detail on the right in the longest exposure. Both display branches show detail
across the scene. Keep the image list and the **Exposure times** (seconds) in
the response and merge blocks in the same order when substituting a bracket.

The graph starts with previews only. To reproduce the tutorial's file exports,
connect **Save image** to the radiance output and choose a new `.hdr` path.
Use separate `.png` paths for the two 8-bit display outputs.

Adapted from [OpenCV's HDR imaging tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/photo/hdr_imaging/hdr_imaging.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The bundled files replace the tutorial's
external exposure stack.

## Fixture

These original 240 × 144 BGR images model one static scene with a
linear radiance gradient, local contrast patterns, and a display-encoded
camera response. Each exposure multiplies the linear scene by its duration,
clips to the sensor range, then applies an inverse gamma of 1/2.2 and
quantizes to eight bits. The fixtures are distributed under the repository's
MIT license.

| File | SHA-256 |
| --- | --- |
| 08ms.png | c41c2c26e144b6992a43bf33dc09eecf26e445e2d3235e420bfae9dc75935490 |
| 32ms.png | c0f1fbee3ec22d26347d5160a1dfd79fe4082601de6b51fd25b7be45a8954dc5 |
| 128ms.png | fb94e0f7d1534d9f0f952653c32db65e2b1cbac3dabe13c94e2cd427e664bbe2 |
| 512ms.png | afd291fad260bc36a9eea52eb2a2eef86012aaed5a0222d78d24f0f292e69f13 |
