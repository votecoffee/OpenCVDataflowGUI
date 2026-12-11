# Robust reference training

Open either project and run once in OpenCVDataflowGUI. Two blocks receive
the same independent image and inspect it with identical decision settings.
Compare **Result / assessment** or **Result / defect_mask**.

| Project | Mean and standard deviation | Median and scaled MAD |
| --- | --- | --- |
| [Clean](clean.json) | Pass, zero flagged pixels | Pass, zero flagged pixels |
| [Changed](changed.json) | Pass, zero flagged pixels | Fail, all 320 changed pixels and zero extra pixels |

Two of the seven generated training images contain an unusual brightness
excursion in the inspection region. The median recipe limits their
influence. To see the fitted center and variation, open the block's
training dialog and choose **Review trained pixels**. Pick a pixel inside
the rectangle at columns 46–65 and rows 25–40.

Choose **Robust median and MAD** to retrain on your own set of five or
more good, aligned images. Train, check independent good and changed
samples, then Stage and Apply. A single robust reference can reject a
less-frequent but legitimate appearance.

The existing [VisA PCB2 case](../visa_pcb2/README.md) supplies a separate
acquired comparison. Both estimators still reject all four of its held-out
normal boards at the frozen thresholds. The robust estimator increases
flagged area on those normal images and has limited pixel recall across
the four anomalies. [VisA source and CC BY 4.0](https://registry.opendata.aws/visa/)

These two projects and their generated images use the [MIT license](LICENSE).
