# Hue histogram backprojection

Open [the saved project](hue_histogram_backprojection.json) and run once.
**Convert BGR to HSV** and **Extract hue** feed two parallel branches. Open
their **Hue histogram** blocks to compare the tutorial's 25 bins with a
finer 90-bin setting. Both cover the OpenCV 8-bit hue range `[0, 180)`.

The **Hue backprojection** blocks use min–max normalization and a scale of 255.
Each output pixel receives its hue bin's normalized frequency. Bright pixels
belong to more common hue bins. The output retains floating-point weights,
and the two images use the same pixel grid as the photograph.

To try another bin count, change **Bins** in either Histogram block and
run again. The backprojection block reads the bin edges from the histogram
connection.

Recreated from the [OpenCV hue backprojection sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/Histograms_Matching/back_projection/calcBackProject_Demo1.py).
The [VisA PCB2 photograph](../../assets/photograph-sources.md) is by Yang Zou,
Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer (CC BY 4.0).
The tutorial code is licensed under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
