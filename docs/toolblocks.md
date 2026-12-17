# Reusable ToolBlocks

A ToolBlock is both an editable graph and a normal `Block` instance. It has the
same execution, state, result, thumbnail, and typed-port contracts as a primitive
tool. Its public terminals map to selected internal ports; the internal graph can
contain further ToolBlocks. Jobs remain root graphs responsible for acquisition,
execution, and outputs.

## Example workflow

1. Run the initial demo once.
2. Select Grayscale, Gaussian blur, Threshold, and Find contours. Use Ctrl-click or
   drag a selection rectangle. Keep Demo image outside the selection.
3. Choose **ToolBlocks > Create from selected nodes**, and name it **Inspect shapes**.
   The job now shows Demo image connected to one Inspect shapes node.
4. Open **Public terminals**. Rename its input to `image`, and its outputs to
   `overlay`, `mask`, `count`, and `data`. The internal mapping column identifies
   the corresponding child ports. Additional mappings may be added or removed.
5. Select Inspect shapes and choose **Edit internal graph** in the block editor.
   Change the child Threshold or Find contours settings and apply them exactly
   as in the root graph. Select the first two tools and
   encapsulate them again as **Preprocess** to create another nesting level.
6. Run once while inside Preprocess. The root job runs and supplies the input image;
   child records, parent aggregate results, and previews update together.
7. Use **Up one level** to return to the job. Export Inspect shapes, then add it
   again from the library. Wire the same source to the new instance and configure
   its internal expected count differently. Each instance retains separate results.
8. Save the job. Reopening it restores all embedded graphs and interfaces. Import
   the exported definition into another job to reuse the pattern there.

![Nested ToolBlock editing](images/toolblock-editor.png)

## Follow the public terminals inside a ToolBlock

Open **Edit internal graph** to see **Public inputs** and **Public outputs**
alongside the child blocks. **Public settings** appears when the ToolBlock has
promoted parameters. Dashed lines lead to the child port or setting's block.
Hover to read the full mapping. Click a row to select its child, or double-click
to edit the public interface at that row.

The panels follow the saved interface and the child layout. Edits use the
same terminal validation and undo history as **Public terminals**. Remove
a public binding before deleting its child or wiring the bound input internally.

## Promote a child setting

Open **Public terminals** on a ToolBlock, then select **Promote parameter**.
Name the public setting and select its child parameter. Set the value on
the outer block using the child's input control, choices and validation.
Export a configured instance to use its public values as the defaults for a
new import.

Each instance keeps its own values. During execution they supply defaults
to the child blocks. Active child recipes and wired values retain their
usual precedence. To rename a promoted setting, keep its target binding.
Remove a promotion before deleting its child or changing that child to an
incompatible configuration.

### Supply a promoted setting through a wire

In **Public terminals**, enable **Wire input** on a promoted number, Boolean,
or text setting. A connector with the public parameter's name appears on the
ToolBlock. For example, promote Gaussian blur's `kernel` as `blur_size`, enable
its wire, and connect an integer output. Use the inspector value when the
connector is unwired.

The input value replaces the saved public setting for that execution. The same
child recipes and child input behavior apply as with an inspector setting.
For a Threshold child, the order from highest to lowest is its own wired
`value` input, its active recipe setting, the ToolBlock's wired cutoff, then
the applied inspector cutoff. Numeric conversion must be exact. The child's
choices, ranges and cross-field validation still apply. A connected input
without an emission holds the ToolBlock for that scheduling pass. If a wired
setting carries a ticket, it must agree with the other ticketed inputs.

Keep the queue or event coordinator upstream of the processing ToolBlock.
Supply the setting after coordination so it applies to the intended inspection.
A connected terminal follows its promotion when renamed. Disconnect a wire
before removing its terminal.

In project JSON and exported definitions, `parameter_inputs` lists the
promoted names to expose as connectors. Use ToolBlock definition version 3
for this feature. The assistant's project inspection reports the generated
connector under `promoted_parameters.<name>.input` and in the typed input list.
Use the saved-project API's `insert` or `replace` operation to apply a complete
definition and `connect` to wire it.

The [medical registration example](<../examples/SimpleITK Tools/registration_toolblock/README.md>)
uses native medical image connectors and promoted fit and Dice settings.
It includes an importable definition and a headless case runner.

The [tray orientation example](../examples/applications/tray_orientation/README.md)
promotes a slot recipe, angle tolerance, symmetry period and minimum match score.
It includes a reusable definition and a four-image validation set with expected
failure reasons.

The [conveyor pick example](../examples/applications/conveyor_pick/README.md)
exposes clearance, ranking, symmetry and occupancy controls from its internal
selector. Its report remains available when a ticket has no eligible pose.

The [depth-assisted bin-pick example](../examples/applications/depth_bin_pick/README.md)
joins three inputs by ticket inside a ToolBlock. The saved graph retains its
child's project-relative sealed recipe after Save As. Its importable template
lets a new project stage its own recipe.

The [curved-bead example](../examples/applications/curved_bead_inspection/README.md)
promotes the nominal path, threshold, width limits and per-kind defect limits.
It accepts an independent planar calibration and observation mask.

The [surface defect example](../examples/applications/surface_defect_inspection/README.md)
promotes surface count, mask margin, local contrast threshold, and minimum
defect area. Its test labels and masks are independent of the ToolBlock.

The [Code 128 preflight example](../examples/applications/code128_preflight/README.md)
pairs a decoder and camera-image quality checks. It exposes the measurements
and the decoded payloads separately.

The [tracking-label example](../examples/applications/label_text_verification/README.md)
uses the barcode corners to select the printed field and compares independent
reads. It returns a report even when the target barcode or printed line is missing.

The [PCB material color example](../examples/applications/pcb_color_inspection/README.md)
promotes the zone recipe, difference metric and usable-pixel limits. It returns
the per-zone report, a Boolean match and an annotated inspection image.

The [robot-frame measurement example](../examples/applications/robot_frame_measurement/README.md)
accepts metric depth, intrinsics and a camera-to-flange and flange-to-base pose chain.
It exposes measured base-frame XYZ and per-landmark comparison results.

## Publish a reusable library revision

Select a ToolBlock, then choose **ToolBlocks > Publish to library…**. Give it
a library name. Publishing again under that name adds the next numbered
revision. The toolbox lists the saved revisions under **User > Saved
ToolBlocks**. Drag in the exact revision you want. Each insertion embeds a
separate graph and records its library origin in the saved project. Later
publications have no effect on instances already in use.

The library lives in the application data folder, under
OpenCVDataflowGUI/toolblocks. To use a shared folder, set
OPENCV_DATAFLOW_TOOLBLOCK_LIBRARY to its absolute path before launching
the editor. Use **ToolBlocks > Refresh saved library** to discover
publications from another editor. Moving or copying the library means
moving or copying the complete folder, including the revision manifests
and their asset files.

Publication copies declared project-contained assets, such as sealed model
recipes. Save the destination project before inserting a revision that has
these assets. The editor copies the checked files into that project and
refuses to overwrite a different file. Other project-relative file references
become absolute links to their original files. Keep those files accessible
when sharing the revision. The destination also needs the plugins used by the
reusable graph.

Python callers can use `ToolBlockLibrary.scan()` to list revisions and
`ToolBlockLibrary.insert(entry, registry, graph, project_path=...)` to add
one to an open project with the same asset checks as the editor.

## Class structure

```text
Block
  typed inputs / outputs
  parameters / process(inputs) / execute(...) / close()
  latest inputs / outputs / graphics / status / score / timing
  |
  +-- primitive OpenCV, acquisition, output, or custom Python block
  |
  +-- ToolBlock
        graph: Graph containing Block instances
        input_bindings: public name -> Binding(child id, input name)
        output_bindings: public name -> Binding(child id, output name)
        parameter_bindings: public name -> ParameterBinding(child id, parameter name)
        definition / export / from_definition
```

The interface preserves native port kinds and input-required flags. An internal
input cannot be both wired internally and bound publicly. Each public input maps
to one internal input; bind several inputs separately when needed. Public outputs
may publish any child output, including an intermediate result. Internal graphics
are aggregated with child name/id prefixes. Scores aggregate using the minimum
non-null child score. Any child inspection failure makes the ToolBlock fail;
execution errors or skipped children make it error and block dependent execution.
Errors identify the child tool. Clearing results recursively clears child histories.

Encapsulation validates the replacement graph before changing the job. A selection
that would create a cycle is rejected. Existing external wires and enclosing public
bindings are remapped. Nested terminal renames preserve their enclosing mappings.
Deleting an internal port used by the public interface requires repairing/removing
that binding in Public terminals before the job can be saved or run.

Definitions and embedded projects contain JSON configuration only. Import creates
independent graph instances; native resources and prior execution histories are not
copied. Imported templates are available for the session. Published library
revisions persist across sessions, and inserted instances keep their own
configuration. Definitions that expose promoted settings use ToolBlock version
2, and those with wired promoted inputs use version 3. The loader accepts all
three versions. The nested canvas renders the public boundary from these
saved mappings. An operator job manager remains on the roadmap.
The loader limits nesting to 16 levels. Cancellation and resource cleanup recurse
through nested ToolBlocks, subject to the same cooperative-stop limits as other tools.
