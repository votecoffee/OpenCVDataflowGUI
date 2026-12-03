# Floating-point image codecs

Open `project.json` and **Run once**. It reads an original float32 color TIFF
whose samples exceed one. The TIFF encode/decode branch must report **maximum
absolute error 0**. The Radiance HDR branch must pass a **0.0625** error limit
for this fixture, while showing a nonzero error from RGBE quantization.
`float64.json` separately verifies exact float64 RGBA TIFF storage, including
negative values, alpha and channel precision beyond float32. Independent TIFF
readback verifies both samples and the alpha declaration. Open `exr.json` for
a lossless float32 EXR round trip after [enabling EXR support](../../../docs/openexr-codecs.md).
Open the filmstrip result to see the decoded image. The normalized display and raw numeric
inspection both use the round-tripped data.

The fixtures, projects and generator are original content under the repository's
MIT license. Regenerate from the repository root with
`python "examples/opencv tools/float_image_codecs/generate.py"`.

**Encode image in memory** and **Save image** share their codec controls:

- TIFF supports uint8/uint16 and float32/float64 gray or color/alpha images.
  Explicit lossless compression defaults to none, avoiding the native float32
  color LogLuv default. LZW, deflate, packbits, predictors and strip height are
  configurable. Floating prediction requires float samples; horizontal
  prediction requires integer samples. Predictors apply to LZW/deflate.
- Radiance HDR requires nonnegative float32 RGB/BGR without alpha and samples
  below `2**127`. RLE and uncompressed modes both use lossy shared-exponent
  RGBE values. Dim channels can lose precision beside bright channels, and
  values below approximately `1e-32` can become zero. Use TIFF for signed or
  exact floating data.
- EXR supports signed float32 gray, RGB and RGBA, with float32 or quantized
  float16 storage. The EXR example uses lossless ZIP and checks for zero
  absolute error. Use the OpenCV codec or install the optional `exr` extra
  for the standard contrib wheel.

**Decode image from memory** restores the packet's channel order. Use
`pixel_depth=unchanged` in **Load image** to preserve file samples. Float64
RGB/RGBA conversion retains double precision; float64 HSV/Lab conversion still
requires an explicit supported depth. Multipage TIFF output/replay also supports
floating pages. Image payloads, including frames and tickets, stay on encoded
connections; graph payloads are not serialized into the external image file.

The normalization node is a separate display branch. Storage and verification
use the original sample values. Existing image files are preserved by the saver;
choose a new output path when testing file output. PNG/JPEG reject unsupported
floating input rather than silently converting it to 8-bit.

API reference: [OpenCV image codecs](https://docs.opencv.org/4.x/d4/da8/group__imgcodecs.html).
