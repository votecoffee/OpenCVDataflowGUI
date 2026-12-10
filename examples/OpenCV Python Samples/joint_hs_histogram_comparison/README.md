# Compare joint hue–saturation histograms

Open [the saved project](joint_hs_histogram_comparison.json) and run once.
The joint histogram blocks count how often each pair of hue and saturation
bins occurs. Open their plots in **Results**. Hue increases to the right and
saturation increases upward. Each plot scales its brightest cell to its own
peak count.

Each ToolBlock reports all six OpenCV comparison metrics. Select a comparison
to inspect its outputs or open the ToolBlock to see the individual metric blocks.
The full reference is compared with itself, its lower half, a second PCB
photograph, and a version of the reference with 24 added to each BGR channel.

Both histograms in a comparison use 50 hue bins, 60 saturation bins, and
normalization by total count. The reference compared with itself gives a
correlation of 1 and a Bhattacharyya distance of 0. The distance to its
brightened copy is about 0.293 on the bundled fixture. These are color
distribution comparisons, so relative pixel positions do not affect the score.

Recreated from the [OpenCV histogram comparison sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/Histograms_Matching/histogram_comparison/compareHist_Demo.py).

The PCB2 photographs are from the [VisA dataset](https://registry.opendata.aws/visa/) under CC BY 4.0. See [source credits and preparation](../../assets/showcase/SOURCES.md#visa-pcb-photographs). The OpenCV tutorial is
[Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
