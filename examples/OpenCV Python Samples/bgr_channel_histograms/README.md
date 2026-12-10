# BGR channel histograms

Open [the saved project](bgr_channel_histograms.json), run once, and open
**256-bin B, G and R histograms** in the Results tab. The plot shows the three
channels in their own colors. Use the `histogram` output to inspect each
channel's raw bin counts and summary statistics.

Each channel has 256 bins from 0 to 256, one bin per possible 8-bit value.
The graph uses the app's histogram plot, which also shows per-channel statistics.
The raw bin counts match OpenCV's `calcHist` for all three channels.

Recreated from the [OpenCV histogram calculation sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/Histograms_Matching/histogram_calculation/calcHist_Demo.py).
The [VisA PCB2 photograph](../../assets/photograph-sources.md) is by Yang Zou,
Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer (CC BY 4.0).
The tutorial code is licensed under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
