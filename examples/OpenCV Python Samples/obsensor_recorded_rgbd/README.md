# Replay measured color and depth with Jet

Open [project.json](project.json) and choose **Run All**. Double-click either
filmstrip entry to see three panels from the same ticket, from left to right.

1. The original color crop.
2. A Jet map stretched to the valid depth range of that frame.
3. A Jet map using the same 0.65–1.00 m scale for both frames.

The automatic scale brings out local contrast. The fixed scale gives the
same depth the same color across frames. Both previews show missing returns
in black. The **Samples** output of **Read three measured depth pixels**
reports physical Z in meters. Open a block's **Results** tab to inspect
its individual image or report.

| Frame | Valid returns out of 120,000 | Range in meters | Pixel (50, 50) | Pixel (73, 59) | Pixel (207, 120) |
| --- | ---: | --- | ---: | ---: | ---: |
| 220 | 119,992 | 0.6702–0.9656 | 0.9102 | Missing | 0.7338 |
| 230 | 119,988 | 0.6780–0.9987 | 0.8051 | 0.7995 | Missing |

Coordinates are zero-based in the 400 × 300 crops. The PNG depth values retain
the publisher's 0.1 mm per code. **Recorded RGB-D** converts positive values
to meters and preserves missing returns. The manifest uses pair order as its
clock because these files do not carry capture timestamps. Color and depth
are shown on separate panels, with no geometric registration performed by
this graph.

This is an offline adaptation of the
[OpenCV OBSENSOR tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/videoio/videocapture_obsensor.py)
at 70bf1653 under the [Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
It recreates the color and depth display from paired images. Live Orbbec
capture and driver acceptance require a supported camera and backend.

The real crops come from T-LESS PrimeSense test scene 1, frames 220 and 230,
by Tomáš Hodaň, Pavel Haluza, Štěpán Obdržálek, Jiří Matas, Manolis Lourakis
and Xenophon Zabulis (WACV 2017).
[Dataset and paper](https://cmp.felk.cvut.cz/t-less/) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ·
[Source revisions, crop and hashes](provenance.json).

Copy this folder with its assets to run it elsewhere. To regenerate it from
the full checkout's attributed source captures, run
`python "examples/OpenCV Python Samples/obsensor_recorded_rgbd/build_example.py"`
in the application Python environment.
