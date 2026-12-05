# Mahotas shape and texture descriptors

Install the optional backend with `python -m pip install ".[mahotas]"`.
Open [mahotas_descriptors.json](mahotas_descriptors.json) and run once.
The four branches view separate windows in the same synthetic chart.

- Compare **Vector** on **Silhouette** and **Quarter-turn silhouette**.
  The 25 Zernike magnitudes agree to floating-point precision after a
  90° rotation. **Report** records the foreground count, fitted center,
  disk radius, and ordered moment names.
- Compare **Vector** on **Stripes** and **Checkerboard**. The windows have
  the same two intensity levels and the same counts at each intensity.
  The different spatial arrangements produce different PFTAS vectors.
  **Report** gives the threshold and 54 ordered feature names.

Zernike uses positive foreground and accepts arbitrary masks or regions.
PFTAS measures pixel neighborhoods on the full window or a filled
rectangle from a mask or region. The volume variant accepts scalar
uint8 or uint16 SimpleITK images and optional cuboid masks on the same
physical grid. It returns 162 features in voxel-neighborhood order.

The chart is original and MIT-licensed. [build_example.py](build_example.py)
regenerates the chart and graph in a new destination.
[Mahotas feature documentation](https://mahotas.readthedocs.io/en/latest/features.html)
