"""Audit native OpenCV EXR against the standalone OpenEXR Python library."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

COMPRESSION = ("NO", "RLE", "ZIPS", "ZIP", "PIZ", "PXR24", "B44", "B44A", "DWAA", "DWAB")
LOSSLESS = COMPRESSION[:5]


def audit(cv, exr):
    if not cv.haveImageWriter(".exr"):
        raise SystemExit("Active cv2 build needs a working OpenEXR encoder")
    rng = np.random.default_rng(125)
    records = []
    with TemporaryDirectory(prefix="audit-exr-") as folder:
        path = Path(folder) / "verification.exr"
        for layout in ("Y", "BGR", "BGRA"):
            shape = (33, 41) if layout == "Y" else (33, 41, len(layout))
            source = rng.uniform(-2, 8, shape).astype(np.float32)
            for storage, dtype in (("FLOAT", np.float32), ("HALF", np.float16)):
                stored = source.astype(dtype)
                planes = {
                    name: stored if layout == "Y" else np.ascontiguousarray(stored[..., index])
                    for index, name in enumerate(layout)
                }
                for compression in COMPRESSION:
                    compression_flag = getattr(cv, f"IMWRITE_EXR_COMPRESSION_{compression}")
                    options = [
                        cv.IMWRITE_EXR_COMPRESSION, compression_flag,
                        cv.IMWRITE_EXR_TYPE, getattr(cv, f"IMWRITE_EXR_TYPE_{storage}"),
                    ]
                    header = {
                        "compression": getattr(exr.Compression, f"{compression}_COMPRESSION"),
                        "type": exr.scanlineimage,
                    }
                    if compression in ("DWAA", "DWAB"):
                        options.extend((cv.IMWRITE_EXR_DWA_COMPRESSION_LEVEL, 36))
                        header["dwaCompressionLevel"] = 36.0
                    ok, encoded = cv.imencode(".exr", source, options)
                    if not ok:
                        message = f"Native encode failed for {layout}/{storage}/{compression}"
                        raise ValueError(message)
                    path.write_bytes(encoded.tobytes())
                    for writer in ("opencv", "openexr"):
                        if writer == "openexr":
                            with exr.File(header, planes) as output:
                                output.write(str(path))
                        buffer = np.frombuffer(path.read_bytes(), np.uint8)
                        native = cv.imdecode(buffer, cv.IMREAD_UNCHANGED)
                        metadata_image, *_ = cv.imdecodeWithMetadata(buffer, cv.IMREAD_UNCHANGED)
                        with exr.File(str(path), separate_channels=True) as opened:
                            channels = tuple(opened.channels()[name].pixels for name in layout)
                            assert int(opened.header()["compression"]) == compression_flag
                        assert native.dtype == np.float32 and native.shape == shape
                        assert all(channel.dtype == dtype for channel in channels)
                        external = channels[0] if layout == "Y" else np.stack(channels, axis=-1)
                        np.testing.assert_array_equal(native, metadata_image)
                        np.testing.assert_array_equal(native, external.astype(np.float32))
                        error = float(np.max(np.abs(native - stored.astype(np.float32))))
                        if compression in LOSSLESS:
                            assert error == 0
                        records.append({
                            "layout": layout, "storage": storage, "compression": compression,
                            "writer": writer, "maximum_error_after_storage_conversion": error,
                        })
    return {"opencv": cv.__version__, "openexr": exr.__version__, "roundtrips": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll-dir", type=Path, action="append", default=[])
    parser.add_argument("--report", type=Path, help="Create a new qualification receipt")
    args = parser.parse_args()
    with ExitStack() as stack:
        for directory in args.dll_dir:
            if not hasattr(os, "add_dll_directory"):
                parser.error("--dll-dir is available on Windows")
            stack.enter_context(os.add_dll_directory(directory.resolve(strict=True)))
        import cv2
        import OpenEXR

        result = audit(cv2, OpenEXR)
    if args.report:
        with args.report.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"Verified {len(result['roundtrips'])} cross-reader EXR round trips")


if __name__ == "__main__":
    main()
