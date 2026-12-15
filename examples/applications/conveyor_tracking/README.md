# Conveyor tracking

**Data:** controlled synthetic fixture with explicit reference geometry or labels.

Find repeated parts in a synthetic moving sequence and track them using encoder displacement.

Open [`conveyor_tracking.json`](conveyor_tracking.json) with **File → Open…**. Run continuously or use `--repeat 15` with the headless runner. Inspect the tracks and projected positions after several frames.

Use the [recorded encoder replay](recorded_encoder/README.md) to match exposure
stamps to encoder feedback across clocks, interpolate through rollover, and
hold tracking on a gap.

The [projection variant](recorded_encoder/README.md#update-tracks-between-camera-frames)
updates known parts from independent encoder readings between camera frames.
The [inspection-line variant](recorded_encoder/README.md#report-a-downstream-crossing)
reports a single crossing event at a downstream lane.

[All examples](../../README.md)


## Controlled fixture

Generated images and encoder positions provide exact motion/ticket truth; real encoder-correlated capture data remains needed.

New application showcase variants should prefer suitable, attributed real captures.
