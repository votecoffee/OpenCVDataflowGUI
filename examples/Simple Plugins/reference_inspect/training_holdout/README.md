# Check how a sample affects its own inspection

Open a project and select **Open training and check a sample**. Open
**Train reference inspection…**, choose the named image from the filmstrip,
then click **Check selected sample…**.

| Project | Filmstrip sample | Expected comparison |
| --- | --- | --- |
| [Nominal](check_nominal.json) | **Nominal capture 1** | Passes with either fit. |
| [Bright patch](check_bright_patch.json) | **Bright patch entered as good** | Passes with its contribution included. The refit flags the full 432-pixel patch. |

The two projects share a five-image simulated recipe. Both comparisons keep
the stored alignment, masks and inspection settings. Use **Export comparison…**
to keep both overlays, defect masks and the report.

The generated images and configuration use the [MIT license](LICENSE).
