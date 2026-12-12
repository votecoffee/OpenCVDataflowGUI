# Fuzzy restoration with support masks

Open [fuzzy_support.json](fuzzy_support.json) and select **Run Once**.
Select **One pass · partial repair**, then open **Results** to inspect
the repaired image and the unsupported mask. The first pass restores
14 of 49 pixels. Its incomplete result carries the image and the mask
of the remaining 35 pixels to **Finish the remaining holes**.

The lower branch completes the same repair in one block. Its pass
history reports 14, 24, and 49 supported pixels at radii 2, 3, and 4.
**Repair pass** marks which pass supplied each estimate. Both branches
finish with the same byte image on this fixture.

| Output | Meaning |
| --- | --- |
| Repair mask | Pixels synthesized by this block |
| Support mask | Known input pixels and newly repaired pixels |
| Unsupported mask | All missing pixels still without a published estimate |
| Repair pass | One-based pass for published repairs, zero elsewhere |
| Complete | Every requested repair has support |

Set **Incomplete Policy** to **Emit Partial** to publish supported
repairs when the budget runs out or a hole has insufficient support.
The block reports a failed result for an incomplete request. A downstream
block set to **Continue** can use the emitted image and unsupported mask.
The default **Error** policy keeps incomplete repairs from emitting.

Nonzero input mask pixels are missing. An optional region limits writes,
so masked pixels outside it remain unsupported and retain their input
values. Multi-step uses the most complete single radius. Iterative repair
keeps each completed estimate and can use it to support the next pass.
[OpenCV F-transform iteration](https://docs.opencv.org/5.0/extra_modules/f0_math.html)

The [clean ramp](assets/clean.png) and damaged image come from the original
[fuzzy restoration fixture](../fuzzy_restoration/README.md) and use the
repository license.
