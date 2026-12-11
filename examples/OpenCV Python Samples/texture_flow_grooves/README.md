# Visualize the direction of circular grooves

Open [texture_flow_grooves.json](texture_flow_grooves.json) and click **Run**.
Open **Tangent left, normal right** to compare the two overlays. The left
glyphs follow the grooves. The right glyphs point across them. A glyph is
an unsigned axis, so a direction and its 180° reversal are equivalent.

Both branches use a 15 × 15 structure tensor with a 3-pixel Sobel aperture
and a minimum coherence of 0.8. **Valid** flags pixels with a reliable
direction. Use it when reading **Orientation**, since the angle image
uses zero for pixels without a direction. **Orientation preview** colors
the valid pixels by their direction.

The [synthetic grooves](assets/concentric_grooves.png) and
[analytic reference](assets/groove_truth.json) are MIT. In the verified
annulus, both branches stayed within 0.62° of the known radial or tangent
axis. The flat center and exterior probes emitted no directions.

Adapted from [OpenCV's texture-flow direction example](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/texture_flow.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
