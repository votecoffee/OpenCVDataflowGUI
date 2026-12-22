# Code 128 quality preflight

Open [project.json](project.json) and choose **Run All**.
The reusable ToolBlock decodes Code 128 with ZXing-C++, then checks the
photographed symbols across several scanlines. A symbol can remain readable
while failing the configured image-quality limits.

| Ticket | Decoded | Preflight result |
| --- | ---: | --- |
| `01_clear_photo.jpg` | 2 | Both symbols pass. |
| `02_small_routing_code.jpg` | 2 | The tracking symbol passes. The routing symbol averages about 1.49 source pixels per module, below the 2.0 limit. |
| `03_low_contrast.png` | 2 | Both symbols fail contrast. Their scanline contrast is about 0.22–0.24 on the 0–1 scale, below 0.40. |
| `04_clipped_quiet_zone.png` | 1 | The left margin reaches the crop edge after about eight observed modules. The recipe requires ten. |
| `05_no_symbol.png` | 0 | The ticket fails with no matching decoded symbol. |

Open the result filmstrip to review the symbol outlines and passing-scan
counts. Inspect the ToolBlock's `report` for each scanline's contrast,
inferred resolution, width error, and observed light margins. Choose
**Results → Validation image sets → Code 128 preflight controls**
to score the five ticket verdicts and their expected failure reasons.

![Photographed Dynamsoft shipping label with Code 128 symbols](assets/01_clear_photo.jpg)

## Use the ToolBlock

1. Install the optional dependency from the repository root.
   `.\.venv\Scripts\python.exe -m pip install -e ".[barcodes]"`
2. Import [code128_preflight.toolblock.json](toolblocks/code128_preflight.toolblock.json)
   and connect an 8-bit ticketed camera image. Use dark bars on a lighter
   background. Keep the entire symbol and its surrounding light margins
   inside the camera view.
3. Tune the required scan fraction and limits for contrast, source pixels per
   module, bar/space width variation, and quiet-zone length. The optional
   `target_prefix` restricts which decoded symbols are measured. The decoder's
   `minimum_reads` still counts all Code 128 reads.
4. Connect `report` to **Final ticket judgment** to retain pass/fail even when
   the decoder returns no symbol. The **Code 128 quality preflight** block can
   also be used separately with a same-frame decoder's code records.

The block samples the middle half of the outlined symbol with a projective
transform. It measures the gap between the 90th and 10th image percentiles,
infers module pitch from alternating bar and space runs, and compares
element widths with the inferred 1–4 module widths. Censored margins are
observed lower bounds. An unmeasurable profile fails the scan check.

These limits apply to camera pixels and grayscale intensity. ISO/IEC 15416
grading requires the standard's calibrated verification methods.
[Linear barcode print-quality standard](https://www.iso.org/standard/83390.html)

[Image sources and changes](SOURCES.md). Run `build_example.py` in the app
environment to regenerate the controls and saved graphs.

## Reject adjacent weak scanlines

Open [scan_runs.json](scan_runs.json) and choose **Run All**. The reader finds
both barcodes in all three inputs. A `1Z` prefix limits preflight to the
tracking symbol. The project requires 75% of its nine scanlines to pass
and allows one consecutive rejected scanline.

| Ticket | Passing scans | Rejected scan indices | Verdict |
| --- | ---: | --- | --- |
| Original photograph | 9/9 | None | Pass |
| Two separated low-contrast bands | 7/9 | 2 and 6 | Pass |
| One continuous low-contrast band | 7/9 | 3 and 4 | Fail for adjacent rejections |

The filmstrip draws over-limit scanlines across the symbol in red.
Open **Check adjacent weak scans in the tracking code → Report** to see the
scanline reasons and `rejected_scan_runs`. Each run uses a zero-based first
scan and a count. The two edited inputs both meet the overall passing
fraction, with weakened scanline contrast of about 0.30 against the 0.40
minimum. Choose **Code 128 consecutive scan controls** in **Results →
Validation image sets** to verify all three verdicts.

**Maximum rejected scan run** counts neighboring failed scanlines in symbol
order. A passing scan ends the run. The limit is inclusive, and `-1` disables
the check. The scan count sets the sampling interval, so review the limit when
changing the number of scanlines. The controls apply contrast edits to crops of
the same photographed label. [Source and edited bands](scan_run_provenance.json).
Run `build_scan_runs.py` to regenerate the companion project and controls.
