"""Run the optional pytesseract adapter in an owned child process."""

import json
import os
import time
from pathlib import Path


def main():
    import pytesseract

    p = json.loads(Path("request.json").read_text("utf-8"))
    pytesseract.pytesseract.tesseract_cmd = p["executable"]
    if p["tessdata"]:
        # The child inherits this directory directly, including spaces in its path.
        os.environ["TESSDATA_PREFIX"] = p["tessdata"]
    config = f"--psm {p['layout']} --oem {p['engine']}"
    if p["whitelist"]:
        Path("ocr-whitelist").write_text(
            f"tessedit_char_whitelist {p['whitelist']}\n", encoding="utf-8"
        )
        config += " ocr-whitelist"

    def remaining():
        timeout = p["deadline"] - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("Tesseract exceeded the OCR time limit")
        return timeout

    report = {
        "pytesseract_version": pytesseract.__version__,
        "tesseract_version": str(pytesseract.get_tesseract_version(cached=True)),
        "available_languages": sorted(pytesseract.get_languages()),
    }
    for index in range(p["count"]):
        data = pytesseract.image_to_data(
            f"crop-{index}.png",
            lang=p["language"],
            config=config,
            output_type=pytesseract.Output.BYTES,
            timeout=remaining(),
        )
        Path(f"crop-{index}.tsv").write_bytes(data)
    if p["detect_orientation"]:
        if "osd" not in report["available_languages"]:
            orientation = {"status": "unavailable", "reason": "Missing osd.traineddata"}
        else:
            try:
                detected = pytesseract.image_to_osd(
                    "orientation.png",
                    output_type=pytesseract.Output.DICT,
                    timeout=remaining(),
                )
                detected.pop("page_num", None)
                orientation = {"status": "ok", **detected}
            except pytesseract.TesseractError as exc:
                orientation = {"status": "unavailable", "reason": str(exc)[:384]}
        report["orientation"] = orientation
    Path("report.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
