# Fast bilateral solver

Open [sparse_signal.json](sparse_signal.json) and choose **Run Once**. The
guide separates three vertical bands. The signal supplies six measured patches
in the first two bands, and the confidence image marks their 150 pixels.
Select **Reconstruct measured bands** to inspect the output and its support
mask.

| Guide band | Result | Supported pixels |
| --- | --- | ---: |
| Left | Recovered intensity 53 at every pixel | 4,608 |
| Middle | Recovered intensity 187 at every pixel | 4,608 |
| Right | Kept the input value 83 | 0 |

The block preserves the signal's numeric depth and alpha. The confidence port
takes a monochrome uint8 or normalized float32 image. A mask or region limits
the pixels the block replaces. The solve can still use confident samples
elsewhere in the aligned input. An unsupported guide component keeps its
original pixels and appears black in **Supported**.

**Auto** uses the OpenCV solver on Eigen-enabled builds when the guide bins
fit OpenCV's coordinate range. It uses SciPy on the standard contrib wheel or
when the bins exceed that range. Both backends preserve unobserved components.
The OpenCV path adds internal anchors to make their disconnected systems
solvable and uses the same support mask when replacing pixels.

The report identifies the backend. SciPy reports convergence and per-channel
residuals. A nonconverged SciPy run keeps its current estimate and records a
failed block judgement. OpenCV prints its iteration diagnostics without returning
them through the filter API. The JSON CLI sends those diagnostics to stderr.

## Native qualification

OpenCV 5.0.0 with Eigen 3.4.1 recovers the same band intensities and support
mask as SciPy. Before conversion back to uint8, the maximum native error on
the recovered bands was under 0.002 intensity levels. The focused tests also
check a small dense reference system and a signed RGBA signal with fractional
confidence, a selection mask, and an unobserved component.

To reproduce with a dedicated Python build, use matching OpenCV and contrib
5.0.0 sources. Configure `WITH_EIGEN=ON` and point CMake at Eigen 3.4.1 and
the contrib modules. For a narrow build use `BUILD_LIST=ximgproc,photo,python3`.
Put its Python module and this repository's `src` on `PYTHONPATH` in a
scratch environment. Run the direct block tests from the checkout.

```powershell
python -m pytest -q tests/test_fast_bilateral_solver.py -k "not saved_sparse_signal"
```

Run the saved graph tests with the full contrib wheel or a full Eigen-enabled
application build.

The example images and graph are original MIT assets. The SciPy backend
implements the sparse bilateral-space optimization described by Barron and
Poole. [The Fast Bilateral Solver](https://research.google/pubs/the-fast-bilateral-solver/)

The native build requirement is defined in the OpenCV source.
[OpenCV contrib solver source](https://github.com/opencv/opencv_contrib/blob/5.0.0/modules/ximgproc/src/fbs_filter.cpp)
