# Unload a packed bin from the top

Open **overlay** in Results after each run. The yellow cup marks the highest
eligible contact on that capture. The empty frame has no yellow cup.
Purple pixels on the missing-return control show unobserved depth.

Start with 18 box-shaped parts at three heights. Several upper parts are
offset, so the camera sees an exposed strip of the part below. The renderer
returns only the first surface hit by each camera ray. The picker receives
depth and its trained bin calibration. Part IDs and visibility are used
afterward to verify the choice and remove that part from the next rendered
capture.

Open [Clear the packed bin](clear_packed_bin.json) and select **Run once** to
step through the recaptures. The SimpleBinPicking **graphics** thumbnail opens
in **Flyaround**. The first-ranked tool pose identifies the next removal.
The **picks** and **report** outputs show contact support, clearance and
alternate poses. Use the final frame to see the empty-bin outcome.

Ranking is **height**, so the highest measured eligible contact is proposed
first. Contact and clearance use the same checks on every capture. Multiple
proposals on one part are alternatives. The replay selects one contact and
recomputes on the next capture.

[Hold for another view](hold_for_another_view.json) starts from the packed bin
with artificial missing depth returns on the part surfaces. The expected
decision is zero eligible picks. Compare the unknown and rejected evidence
with the first packed-bin capture.

[Pick only target housings](pick_target_housings.json) demonstrates a mixed
tote. A supplied label image identifies the target housings. The planner
finds a contact on a shorter housing while the taller items still contribute
to collision evidence. The example supplies synthetic upstream labels.

[Ground truth](ground_truth.json) records part locations, visible pixel counts,
selected IDs and measured heights. These are original synthetic depth
controls. Removal is a renderer operation. Robot trajectories, grasp physics
and industrial sensor qualification are separate.
