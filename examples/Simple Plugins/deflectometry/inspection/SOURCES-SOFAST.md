# SOFAST mirror-facet replay sources

Courtesy OpenCSP. **OpenCSP Team**, *OpenCSP: An Environment for Collaborative
CSP Optical Technology Development*, Sandia National Laboratories,
National Solar Thermal Test Facility. [Project](https://opencsp.sandia.gov/)
· [Data license, CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The [dataset credits](../dev/DATASET_CREDITS.md#opencsp-sofast-landscape-nsttf-facet)
identify the publisher archive, original member hashes, four-step phase
declaration and camera-code reduction. The eight original reduced X/Y arrays
and the frozen reference are reused from the existing SOFAST example.
**Recorded** copies the original declaration under a readable filename.
**X phase order** rotates the four X image references by one slot with the
declared frame IDs and phases held fixed. **Limited support** keeps the
original frame assignments and removes columns 355–434 from the test mask.

The real images, derived mask and SOFAST-derived example outputs retain
CC BY-SA 4.0. The original data-license file is in the
[portable gallery](../portable_phase/assets/sofast/OpenCSP_Box_license.txt).
The authored graph and builder code use MIT.

These are controls for acquisition order, mask coverage and wrapped-phase
interpretation. The supplied termination limits define the example verdicts.
The source provides camera codes and a facet mask, with no independent
defect labels or physical displacement measurements for these controls.

Rebuild the manifests, mask and project from the pinned assets using the
application's Python.

```powershell
python "examples/Simple Plugins/deflectometry/inspection/build_sofast_review.py"
```
