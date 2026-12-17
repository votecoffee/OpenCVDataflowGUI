# Plugin dialogs

A trusted Python plugin can add a button to a block's **Configuration**
inspector. Set `plugin_dialog_label` on the block class and implement
`create_plugin_dialog(self, parent, parameters, context)`. Registration stays
the same. The desktop editor calls the factory on the Qt GUI thread when the
user clicks the button. Import Qt inside the factory if the rest of the plugin
can load and run independently of the GUI.

Return a fresh PySide6 `QDialog` built with the supplied `parent`. The host
opens it as a window-modal popup and owns its lifetime. The plugin can use any
Qt widgets, provide a read-only view, or implement its own editor and preview
workflow. [Qt dialog reference](https://doc.qt.io/qtforpython-6/PySide6/QtWidgets/QDialog.html)

Set `plugin_dialog_modeless = True` to let users keep the popup open while
working in the graph or running it. The popup belongs to the selected block.
Changing the selection, leaving the inspector, or saving to a different
project directory closes it.

## Read-only completed-result review

Set `plugin_review_dialog_label` and implement
`create_plugin_review_dialog(self, parent, context)` to add a separate button to
the inspector's **Results** page. Return a fresh PySide6 `QDialog`. The host always
shows it modelessly, with one review popup per selected block. Reopening raises
the existing popup. Training/configuration and review have independent dialog
slots and contexts, and can both receive output publications. Starting a run
leaves the Results popup open, including for blocks with modal configuration.

The review factory receives **no parameter draft**. Accepting or rejecting it
does not stage parameters, call the training factory, validate an unrelated
inspector draft, run the block or apply configuration. It may open before a run
or while a job runs; capture availability is reported by the context. Plugins
should provide an explicit Capture latest action that calls
`snapshot_processed_execution(input_ports=..., output_ports=...)`, and display
the captured completed-model evidence without loading a configured recipe or
repeating a search. Output subscriptions may update an availability indicator;
the host does not automatically capture or execute for review.

The host owns popup/context disposal on close, selection changes, inspector
hiding, graph replacement, project-directory changes and application shutdown.
Private captured packets can outlive the window. Factory exceptions and invalid
return types are logged and shown as warnings; subscriber failures are isolated
as for configuration dialogs. A later retry can open a new popup. The assistant
block schema reports `capabilities.plugin_review_dialog` without opening a factory.
Trusted plugins remain responsible for honoring the read-only review contract.

The bundled [SimpleClassify review](<../examples/Simple Plugins/image_classification/vegqual/README.md#compare-completed-frames>)
demonstrates selecting a frozen ticket, comparing captured class scores and
previewing thresholds. Its offscreen checks cover both classifier profiles
through the actual Results action, including saved model assets and exports.

The bundled [SimplePatternMatch review](<../examples/Simple Plugins/pattern_matching/README.md#review-a-completed-match>)
demonstrates comparing frozen pose measurements or reviewing a completion with
zero accepted fits. The offscreen checks cover a saved PCB recipe, a wired
recipe, and learned parallax through the Results action, including ticketed
exports and the exact consumed pixels.

The bundled [SimpleGDRNPP review](<../examples/Simple Plugins/gdrnpp/README.md#review-each-completed-proposal>)
copies retained worker evidence for accepted and rejected poses. The native
dialog browses original verification samples and exports the captured model,
source arrays and graphics after the inference worker has stopped.

The bundled [SimpleFoundationPose review](<../examples/Simple Plugins/foundation_pose/README.md#review-a-completed-score-cohort>)
keeps the full ranked score cohort, paired RGB-D inputs and original
depth-fit evidence for rejected hypotheses. The desktop replay exercises
the native view with both saved assisted captures.

The bundled [SimpleSegmentation review](<../examples/Simple Plugins/pixel_segmentation/README.md#review-a-completed-segmentation>)
compares frozen source coverage and foreground, preserves vote availability,
and previews cutoff and area on retained evidence. The desktop replay
covers observed-empty and unobserved images and verifies exported model
bytes and source pixels.

The bundled [Simple3DLocate review](<../examples/Simple Plugins/3d_locate/README.md#review-a-completed-3d-localization>)
keeps original measured clouds along with accepted and rejected fit evidence.
The desktop replay covers recorded depth samples, capture comparison, and
the insufficient-observation result from an empty scene.

The bundled [Simple3DMeasure review](<../examples/Simple Plugins/3d_measure/README.md#review-a-completed-measurement>)
preserves the consumed cloud, fixture, recorded measurement status, and
residuals. Its desktop replay covers limit previews, paired measurement
changes, and review displays derived from a run with graphics disabled.

The bundled [SimpleBeadDispense review](<../examples/Simple Plugins/bead_dispense/README.md#review-a-saved-moveit-plan>)
checks a saved plan receipt and the original recipe against the completed
nominal layout. Its offline replay verifies checked and partial-plan
geometry, flow availability, and byte-exact evidence export.

The bundled [SimplePalletizer review](<../examples/Simple Plugins/palletizer/occupancy_comparison/README.md>)
compares two completed observations of the same taught pallet. The desktop
replay verifies conclusive gains and losses, missing returns, a declared
block, rejection of changed coverage limits, and export of both run IDs and
the selected slot's annotated cloud.

The bundled [SimpleReferenceInspect review](<../examples/Simple Plugins/reference_inspect/tote_visibility/README.md>)
uses real ARMBench captures to show a clear tote, a loaded tote and missing
observations. It compares common inspected pixels, previews limits on retained
deviations, and withholds the change map when the coverage gate blocks evaluation.

The bundled [SimplePathWidth weld review](<../examples/Simple Plugins/path_width/weld_bead/README.md#compare-completed-welds>)
pairs completed station profiles on the same taught path in three real photographs.
The difficult weld has 13 unavailable width changes. The review keeps these separate
from measured widths outside tolerance, including in previews and published-mask comparisons.

The bundled [SimpleWeld lap review](<../examples/Simple Plugins/weld/lap_seam/README.md#compare-saved-plans>)
matches a saved plan receipt and recipe to the completed nominal weld. The
review isolates checked phases or the rejected request, shows the partial TCP
endpoint, and withholds the gas and arc chart when the receipt lacks a complete
schedule.

The bundled [SOFAST mirror-facet replay](<../examples/Simple Plugins/deflectometry/inspection/README.md#compare-completed-sofast-captures>)
uses a real capture with controlled phase-order and mask changes. The
review compares the frozen X/Y phase maps on common pixels and separately
records lost coverage.

## Draft and apply

`parameters` is a private copy of the current inspector draft. Update the
dictionary before calling `dialog.accept()`. Keep the declared parameter names
and use JSON-compatible values of the corresponding types. For a patch, call
`parameters.update(patch)`. A review-only dialog can leave the draft untouched.

On **OK**, the host validates the whole draft and stages all edits together.
**Run block** and **Live results** can preview the staged values. **Apply
configuration** commits them through the usual inspector workflow. **Cancel**
or leaving the inspector discards popup edits. Starting a graph run closes a
window-modal popup. A modeless popup can stage edits while the graph runs using
the applied configuration. Apply staged edits after the run stops.

In a modeless popup, edits to different fields merge with the current
inspector draft. If the inspector and popup change the same field to different
values, the host discards the popup update and names the conflict. Factory,
validation, and conflict errors appear in **Diagnostics**.

Keep worker state in the dialog or plugin. Deliver worker results to the GUI
thread and discard stale results before editing the draft. Connect to the
dialog's `finished` signal to cancel outstanding work. Use `self` to read
block information and the draft dictionary to propose configuration changes.

## Project and image context

The `context` argument is a `PluginDialogContext` with the following members.

| Member | Purpose |
| --- | --- |
| `block_id` | ID of the block whose dialog opened. |
| `project_dir` | Directory of the current project, or `None` for an unsaved project. |
| `image_outputs` | Cached image outputs at opening or the last refresh. Each entry gives `block_id`, `block_name`, `port`, and `level_count`. |
| `refresh_images()` | Refreshes the catalog from the latest completed outputs published to the editor and returns the new entries. |
| `snapshot_image(block_id, port, *, level=0)` | Returns a private `ValuePacket` containing a copied image and copied wire payload. |
| `snapshot_input_image(port, *, source="connected", level=None)` | Copies an image for a named input of the selected block. |
| `snapshot_input_data(port)` | Returns a private `ValuePacket` for the latest published value and payload on a wired `data` input. |
| `snapshot_input_cloud(port)` | Returns a private `ValuePacket` for the latest published point cloud and payload on a wired `cloud` input. |
| `snapshot_processed_inputs(ports=None)` | Copies selected retained inputs from one completed execution of the dialog's block into a `PluginProcessedInputs` bundle. |
| `snapshot_processed_execution(input_ports=None, output_ports=None)` | Copies selected retained input/output packets atomically from one completion into `PluginProcessedExecution`. |
| `snapshot_connected_inputs(ports=None)` | Copies current wired values together into a `PluginConnectedInputs` bundle, even when the dialog's block has never run successfully. |
| `output_revision` | Number of result publications received by the editor since the popup opened. Starts at zero. |
| `subscribe_outputs(callback)` | Calls `callback(revision)` on the GUI thread after a publication and returns an unsubscribe function. |

Run the graph in a profile that retains input and output previews, such as
Debug, to populate the cache. Use `refresh_images()` on the GUI thread
before taking a new snapshot in a modeless dialog. The catalog and snapshot API
are available for the life of the popup. Copies already taken can outlive it.
Select any cached image output and use a zero-based level for a pyramid, with
level zero as the largest. Snapshots retain pixel depth, channel encoding,
spatial and pyramid transforms, and ticket metadata. You can keep separate
reference and preview snapshots and process the copies in a plugin worker.
Store asset paths and IDs as normal block parameters if the graph needs them.

### Capture a block input

Call `context.snapshot_input_image("image")` to follow the wire into the
block. It uses the cached upstream output and the inspector's pyramid level
at popup opening. Pass `level=N` to select a different level. For inputs
that receive a whole pyramid, a capture defaults to its largest image.

Use `source="processed"` to capture the last input the block received.
That capture keeps the actual level, ticket, and outcome, even if a newer
image on the wire was rejected. It also works for injected inputs inside a
ToolBlock. When the block received a single image, this capture contains
that image at its original coordinates. When it received a whole pyramid,
you can select a level with `level=N`.

Both captures read the catalog at opening or the last `refresh_images()`.
The method raises a `ValueError` when the input image is unavailable.

For a wired pose or other data port, call `context.snapshot_input_data("pose")`
on the GUI thread. It reads the latest published upstream result directly.
A missing wire or absent output raises `ValueError`. When combining snapshots,
check acquisition tickets and coordinate roots before treating the values as
observations from the same image.

For a point-cloud input, use `context.snapshot_input_cloud("scene")` on the
GUI thread. It copies XYZ, colors, normals, units, coordinate frame, and payload
metadata from the latest published upstream result. It validates the target
cloud port and rejects missing or absent values. Editing the captured cloud
does not modify the graph's cached cloud.

For retained source-point picking, orbit/zoom, editable XYZ region boxes and
datum/segment overlays, use the reusable
[native cloud-teaching widget](cloud-teaching.md). The plugin owns its draft,
undo history, fitting and Stage/Apply policy; overlays never become sensor rows.

### Capture several consumed inputs together

Use `snapshot_processed_inputs` for a trainer that needs an image, point cloud,
camera model, pose, or other inputs from the same block execution. Call it on
the GUI thread, then hand the returned private bundle to a worker. It reads the
latest completed execution published to the selected block, independently of
`refresh_images()`. It does not read newer upstream outputs, select a new
pyramid level, run the block, or alter the inspector draft.

```python
bundle = context.snapshot_processed_inputs(["scene", "depth_scene", "camera"])
scene = bundle.inputs["scene"]       # ValuePacket: value and payload
depth = bundle.inputs["depth_scene"]
camera = bundle.inputs["camera"]
# Hand bundle to a plugin worker; retain its snapshot_id with a training asset.
```

Omit `ports` to copy every provided, retained input. Explicit names must be
unique declared inputs; requesting an absent optional input raises `ValueError`
without returning a partial bundle. Images keep their encoding, depth and
consumed pyramid level. Point clouds keep units, frame, colors, normals,
pixel indices and metadata. The packets, arrays and nested payloads belong to
the caller and can outlive the popup. Request only needed ports to limit copies.

The bundle also contains `block_id`, `passed` from the completed result,
`execution_count`, `output_revision`, and a fresh `snapshot_id` for this copy.
The execution count is a diagnostic counter that can reset with runtime state.
The output revision counts editor publications; another block can advance it.
Neither field nor the snapshot ID is an acquisition identity. A block using
latest-input coordination can consume values from different acquisitions in
one execution. Check each packet's tickets, timestamps and coordinate frames,
and use graph input coordination when acquisition pairing is required.

A failed inspection can still provide a completed capture. If a newer input
was rejected, the bundle retains the previous completed execution's inputs
and judgment. An exception without a completed result is unavailable.
Missing history raises `ValueError`; run again with input retention, such as
the Debug profile. Switching profiles alone does not recreate history. Captures
on another thread, after popup closure, or while the selected block object is
executing raise `RuntimeError` without waiting for work to finish. During a
modeless graph run, the editor's last completed publication remains available.

### Review one completed execution without rerunning

For a matcher that declares `matches` and `review` outputs:

```python
completed = context.snapshot_processed_execution(
    input_ports=["image"], output_ports=["matches", "review"]
)
image = completed.inputs["image"]
matches = completed.outputs["matches"]
review = completed.outputs["review"]
# Values and arbitrary namespaced payloads are private copies from the same run.
```

`PluginProcessedExecution` extends `PluginProcessedInputs` with `outputs`, `score`
and `message`. Each input/output entry is a `ValuePacket`; output payloads retain
the plugin's own completion/model-review tokens unchanged. A ticket, timing span,
execution count or publication revision alone is not a unique invocation identity.
Plugins own their immutable completed-model/fit caches and their correlation tokens;
the context does not reload a recipe, retrain, search, execute, or mutate drafts.

Flyaround draws a foreground ring when point-cloud metadata contains
`selected_row` with a valid zero-based point index. The ring follows the
original row through orbiting and display decimation.

Both subsets default to all available declared ports. Pass `[]` to avoid copying
an unneeded side, and request only needed outputs to avoid duplicating overlay
images. `NO_VALUE` outputs and absent optional inputs are omitted by default;
requesting one explicitly, an unknown name, or a duplicate rejects the whole capture.
The selected block's execution lock protects the joint copy and status. Captures
have the same owner-thread, active/closed and previous-completion rules as input
snapshots. A rejected newer input leaves the earlier completed pair available;
a processing exception makes it unavailable. The private copy can outlive the popup.

Both input and output preview retention are required. Lean summaries are never
returned as real output values. Output availability belongs to the completed run,
so switching to Debug after an unretained completion does not recreate its data;
run again in Debug. The internal retention marker is not a primary output,
serialized project field or connection payload. It does not add image copies to
processing; the API copies only when explicitly called.

A file/manifest-driven plugin may complete with no wired values when every input
is optional. After that Debug completion, pass `input_ports=()` explicitly to
capture its retained output/report pair. The capture has an empty input mapping;
it does not manufacture an image input or invoke training. Missing required inputs
still reject capture. Default/input-only snapshots retain their existing history
checks. Completion retention is tracked even for an empty mapping: switching from
Balanced/Lean to Debug, or clearing input history by changing profiles, requires
a fresh Debug execution before this empty-input capture becomes available.

## Capture a connected bundle before training

An unconfigured tool can capture its connected depth/image, camera model, pose,
cloud or other inputs together with `snapshot_connected_inputs`. It does not need
a completed execution of the target tool and does not execute the graph:

```python
bundle = context.snapshot_connected_inputs(["depth", "camera", "bin_pose"])
depth = bundle.inputs["depth"]
camera = bundle.inputs["camera"]
pose = bundle.inputs.get("bin_pose")  # Optional missing inputs are omitted.
# Store bundle.publication_id and snapshot_id with the training/reference record.
```

Names must be unique declared input ports; omit `ports` to request all inputs.
Missing required values raise `ValueError`; absent optional values are listed in
`missing_inputs`. A connected optional port with `required_when_connected=True`
also requires a value. The normal input conversions and draft pyramid-level
selection apply. Values, typed images/clouds and nested payloads are private copies.
`sources` identifies each wired source/port, its execution count/state and whether
that output was retained rather than newly emitted. Failure gates are not applied:
this is a diagnostic/training capture, not a processing invocation.

`publication_id` combines this context's unique identity and its `output_revision`.
Two captures of the same publication share that ID but have different snapshot
IDs. The IDs cannot be compared across dialogs as a global acquisition clock.
The bundle may contain independently acquired or retained source values; inspect
their ticket/timestamp/frame payloads to establish any application-specific match.
It does not claim synchronized exposure or robot/camera pose simultaneity.

Capture on the owning GUI thread before sending the bundle to a worker. The
method takes nonblocking locks on selected sources and target, rejects active
objects, checks for a changed publication, and releases all acquired locks on
failure. A closed context or wrong-thread call raises `RuntimeError`.

## Follow graph outputs

Use `subscribe_outputs` when the popup should react to new graph results.
There is no initial callback. During continuous runs the editor publishes
results at the current run profile's display interval. Pending notices
collapse to the newest revision before dispatch. A notice carries the revision
number. The catalog and pixels are fetched separately, on demand.

```python
def outputs_ready(revision):
    status_label.setText(f"Graph output {revision} is ready")

unsubscribe = context.subscribe_outputs(outputs_ready)
```

Keep callbacks short. Refresh the catalog and copy an image on the GUI thread
when you need one, then hand the copy to a worker for heavier processing. For
live previews, compare the captured revision with `context.output_revision`
before showing a worker result. The host removes subscriptions on close.
Call the returned function to unsubscribe earlier. A callback that raises is
removed and logged in **Diagnostics**. Other subscribers continue.

## Add an image picker

Use `PluginImagePicker` from `opencv_dataflow.plugin_image_picker` inside a
Qt dialog. It refreshes its choices when the editor publishes results and
preserves the selected output and level across refreshes. If an output or
level becomes unavailable, choose another or wait for it to return.

```python
from opencv_dataflow.plugin_image_picker import PluginImagePicker

picker = PluginImagePicker(context, dialog, input_port="image")
picker.captured.connect(receive_image)
layout.addWidget(picker)
```

The optional `input_port` adds wired and last processed input shortcuts.
Those shortcuts use the input's normal level. Choose a graph output to
select its pyramid level explicitly. **Capture image** emits a private
`ValuePacket` through `captured`. Call `picker.snapshot()` to request the
same capture from your own controls. Each picker keeps its own selection, so
a dialog can use separate pickers for reference and inspection images.

See the [custom invert plugin](../examples/user_tools/custom_invert/custom_invert.py)
for a working factory and [its project](../examples/user_tools/custom_invert/README.md)
for the desktop and headless workflows.
