"""Rebuild the Martine withheld-observation control from the prepared real views."""

import json
from pathlib import Path

import numpy as np


def main():
    assets = Path(__file__).resolve().parents[1] / "anchored_relief/assets"
    manifest = json.loads((assets / "martine_orthographic_capture.json").read_bytes())
    manifest["capture_id"] = "martine_orthographic_withheld_band"
    for light in manifest["lights"]:
        original = assets / light["image"]
        image = np.load(original, allow_pickle=False)
        image[:, 34:37] = np.nan
        derived = original.name.replace("orthographic", "withheld_band")
        np.save(assets / derived, image, allow_pickle=False)
        light["image"] = derived
    (assets / "martine_withheld_band_capture.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
