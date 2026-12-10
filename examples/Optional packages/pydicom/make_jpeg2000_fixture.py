"""Recreate the attributed JPEG 2000 Lossless MRI fixtures."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid5

from pydicom import dcmread, dcmwrite
from pydicom.encaps import encapsulate
from pydicom.pixels import pixel_array
from pydicom.uid import JPEG2000Lossless


def tiled_frames(original, encoder, work_directory, split_tile_parts, quality_layers):
    encoding_options = ["-r", "12,4,1"] if quality_layers else []
    if split_tile_parts:
        encoding_options.extend(["-TP", "L" if quality_layers else "R"])
    with TemporaryDirectory(prefix="encode-j2k-", dir=work_directory) as directory:
        plane = Path(directory) / "frame.rawl"
        output = Path(directory) / "frame.j2k"
        for image in pixel_array(original, raw=True):
            height, width = image.shape
            plane.write_bytes(image.astype("<i2").tobytes())
            subprocess.run(
                [
                    encoder, "-i", plane, "-o", output, "-F", f"{width},{height},1,16,s",
                    "-t", "24,20", "-n", "4", "-PLT", *encoding_options,
                ],
                check=True,
            )
            yield output.read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opj-compress", type=Path, help="Use OpenJPEG 2.5.4 to write the tiled fixture.")
    parser.add_argument("--tile-parts", action="store_true", help="Split tiles by resolution or quality layer.")
    parser.add_argument("--quality-layers", action="store_true", help="Write two preview layers and a lossless final layer.")
    parser.add_argument("--work-directory", type=Path, help="Parent of the temporary encoder directory.")
    args = parser.parse_args()
    if (args.tile_parts or args.quality_layers) and args.opj_compress is None:
        parser.error("--tile-parts and --quality-layers require --opj-compress")
    folder = Path(__file__).resolve().parent
    original = folder / "p40_two_frame_excerpt.dcm"
    dataset = dcmread(original)
    name = "p40_two_frame_jpeg2000"
    namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/proteas-p40-jpeg2000"
    if args.opj_compress is None:
        import gdcm
        from make_jpegls_fixture import encode_fragments

        parts = encode_fragments(original, gdcm.TransferSyntax.JPEG2000Lossless)
    else:
        parts = list(tiled_frames(
            original, args.opj_compress.resolve(), args.work_directory, args.tile_parts, args.quality_layers,
        ))
        name += "_tiled"
        namespace += "-tiled"
        if args.tile_parts:
            name += "_parts"
            namespace += "-parts"
        if args.quality_layers:
            name += "_layers"
            namespace += "-layers"
    if len(parts) != int(dataset.NumberOfFrames):
        raise RuntimeError("Expected one JPEG 2000 codestream per original frame")
    dataset.SOPInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/instance').int}"
    dataset.SeriesInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/series').int}"
    dataset.file_meta.TransferSyntaxUID = JPEG2000Lossless
    dataset.PixelData = encapsulate(parts)
    dataset["PixelData"].VR = "OB"
    dcmwrite(folder / "jpeg_2000" / f"{name}.dcm", dataset, enforce_file_format=True)


if __name__ == "__main__":
    main()
