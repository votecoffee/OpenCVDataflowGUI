"""Re-encode the attributed MRI excerpt with OpenJPH 0.32.0."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid5

from pydicom import dcmread, dcmwrite
from pydicom.encaps import encapsulate
from pydicom.pixels import pixel_array
from pydicom.uid import HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ojph_compress", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rpcl", action="store_true", help="Write the HTJ2K RPCL Lossless fixture.")
    mode.add_argument("--lossy", action="store_true", help="Write the irreversible HTJ2K fixture.")
    parser.add_argument("--work-directory", type=Path, help="Parent of the temporary encoder directory.")
    args = parser.parse_args()
    encoder = args.ojph_compress.resolve(strict=True)
    folder = Path(__file__).resolve().parent
    original = folder / "p40_two_frame_excerpt.dcm"
    dataset = dcmread(original)
    frames = []
    progression = ["-prog_order", "LRCP"]
    if args.rpcl:
        progression = ["-prog_order", "RPCL", "-tileparts", "R", "-tlm_marker", "true"]
    encoding = ["-reversible", "false", "-qstep", "0.0005"] if args.lossy else ["-reversible", "true"]
    with TemporaryDirectory(prefix="encode-htj2k-", dir=args.work_directory) as directory:
        samples = Path(directory) / "frame.raw"
        encoded = Path(directory) / "frame.j2c"
        for image in pixel_array(original, raw=True):
            height, width = image.shape
            samples.write_bytes(image.astype("<i2").tobytes())
            subprocess.run([
                encoder, "-i", samples, "-o", encoded, "-dims", f"{{{width},{height}}}",
                "-num_comps", "1", "-signed", "true", "-bit_depth", "16", "-downsamp", "{1,1}",
                "-num_decomps", "3", *encoding, *progression,
            ], check=True)
            frames.append(encoded.read_bytes())
    namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/proteas-p40-htj2k"
    suffix, syntax = "", HTJ2KLossless
    if args.rpcl:
        suffix, syntax = "_rpcl", HTJ2KLosslessRPCL
    if args.lossy:
        suffix, syntax = "_lossy", HTJ2K
        image_type = dataset.get("ImageType", ["ORIGINAL", "PRIMARY", "VOLUME", "NONE"])
        dataset.ImageType = ["DERIVED", *image_type[1:]]
        dataset.LossyImageCompression = "01"
        dataset.LossyImageCompressionMethod = "ISO_15444_15"
        dataset.LossyImageCompressionRatio = f"{len(dataset.PixelData) / sum(map(len, frames)):.6g}"
        dataset.DerivationDescription = "Irreversible HTJ2K transcode of the reversible PROTEAS P40 excerpt"
    namespace += suffix.replace("_", "-")
    dataset.SOPInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/instance').int}"
    dataset.SeriesInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/series').int}"
    dataset.file_meta.TransferSyntaxUID = syntax
    dataset.PixelData = encapsulate(frames)
    dataset["PixelData"].VR = "OB"
    destination = folder / "htj2k"
    destination.mkdir(exist_ok=True)
    dcmwrite(destination / f"p40_two_frame_htj2k{suffix}.dcm", dataset, enforce_file_format=True)


if __name__ == "__main__":
    main()
