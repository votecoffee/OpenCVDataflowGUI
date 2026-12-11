# Reuse optical-flow pyramids in Track points

**Track points (Lucas–Kanade)** (`sequence.track_points`) defaults to
`pyramid_backend = direct`. Its optional `native_cache` backend retains the
latest frame's padded grayscale pyramid and Scharr derivatives for each
stream. A subsequent frame reuses that allocation for forward tracking and
uses both allocations for the optional backward check. Track coordinates,
errors, age, readiness and tickets have the same meaning in both modes.

## Build and use the optional bridge

The default Python installation runs direct tracking. To enable caching, build
the bridge from the repository with a C++17 compiler, CMake 3.21 or later, and
OpenCV 5.0.0 development libraries for the application's architecture. The
bridge and the installed `cv2` must report the same OpenCV version. Windows
x64 was qualified with the official standalone OpenCV SDK.

Run these commands from the checkout in PowerShell. Adjust the SDK paths to
match your installation.

```powershell
cmake -S native/lk_pyramid -B .local/lk-bridge -G "Visual Studio 17 2022" -A x64 -DOpenCV_DIR=C:/opencv/build
cmake --build .local/lk-bridge --config Release
Copy-Item C:/opencv/build/x64/vc16/bin/opencv_world500.dll .local/lk-bridge/Release/
$env:OPENCV_DATAFLOW_LK_BRIDGE = (Resolve-Path .local/lk-bridge/Release/ocvdf_lk_pyramid.dll).Path
opencv-dataflow
```

For a split-library build, make its matching shared libraries discoverable to
the OS loader. Set `OPENCV_DATAFLOW_LK_BRIDGE` to a trusted bridge binary on
each host that runs the cached project. Choose **native_cache** in the block's
parameters. The [Sequence memory example](<../examples/demos/sequence_memory/README.md>)
includes a Track points block driven by a bundled TUM recording. Apply the change and
run the sequence. A missing bridge, incompatible ABI, or missing shared library
produces a block-level error with setup details. Saved projects select the
backend through the dropdown. The executable library path comes from the host
environment.

The block keeps one previous pyramid per active stream and charges its padded
images and derivatives against `max_bytes_mb`. Tracking temporarily holds the
previous and current pyramids. The builder owns its pixels, and graph snapshots
can safely share the immutable allocations. Sequence reset, gap handling,
context changes, and eviction follow the existing sequence settings. Cached
runs report `pyramid_bytes` in the status output.

## Qualification

On the OpenCV 5.0.0 Python contrib wheel, the pyramid builder returns NumPy
images, optionally interleaved with int16 two-channel derivatives. For a 161×129
image, a 21×21 window and maximum level 3, it returns levels of 161×129, 81×65
and 41×33. The returned base image has independent storage. Both Python LK
consumer APIs reject the 12 tested combinations of tuple, list or UMat tuples
with and without derivatives.

Calling single-level Python LK separately on cached pixels reproduced direct
results in the probe. It rebuilt borders and derivatives on each call and was
slower in 15 of 16 timed cases, so the app uses the C++ bridge for caching.

On the Windows OpenCV 5.0.0 SDK, the native cache matched direct CPU tracking
statuses, coordinates, patch errors and minimum eigenvalues across four frame
sizes, including probes at the borders. The table compares the same SDK with
four threads and 200 requested corners on a synthetic translated sequence.
Each median includes building the new frame's pyramid.

| Frame size | Forward direct | Forward cached | Forward and backward direct | Forward and backward cached |
| --- | ---: | ---: | ---: | ---: |
| 640×480 | 2.00 ms | 1.60 ms | 3.96 ms | 2.58 ms |
| 1280×720 | 3.11 ms | 2.25 ms | 6.37 ms | 3.79 ms |
| 1920×1080 | 6.21 ms | 3.80 ms | 13.54 ms | 5.56 ms |

At 161×129 the backward-check test was about 2% slower with four threads.
Measure on the target workload before selecting the cache for deployment.

On the bundled 320×240 TUM sequence, both modes replayed all 12 frames after
Save As and reopening. They agreed on warmup, track IDs within their run,
track ages, coordinates, patch errors and round-trip errors. The first frame
warmed up the tracker, and the remaining frames emitted 170–198 active mature
tracks. The cached pyramid reported 765,780 bytes per frame.

Run the binding audit, then set the bridge environment variable and run the
block parity and reset tests.

```powershell
python scripts/audit_optical_flow_pyramids.py --report NEW_REPORT_PATH.json
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q tests/test_sequence.py -k "native_pyramid or native_tracking"
```

See the [OpenCV optical flow API](https://docs.opencv.org/5.0/main_modules/video_track.html)
and [OpenCV 5.0.0 LK implementation](https://github.com/opencv/opencv/blob/5.0.0/modules/video/src/lkpyramid.cpp).
