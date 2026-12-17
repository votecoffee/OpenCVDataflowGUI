# Industrial integration

The toolbox groups **ControlLogix**, **FANUC**, **Matrox**, **MQTT**, and **ROS 2** tools under
**Industrial integration**. Online blocks start disabled and are unavailable in live preview.
Enable and configure them for the cell's intended endpoint before running a graph.

[Connection health monitors](connection-health.md) provide independent status for
ROS 2, MQTT, ControlLogix, EtherNet/IP and FANUC. Their thumbnails distinguish
protocol alarms from resource warnings; optional outputs and grouped diagnostics
support application supervision without requiring image inputs.

The [industrial integration examples](<../examples/industrial integration/README.md>)
include a runnable synthetic FANUC calibration and disabled wiring templates
for FANUC registers and frames and for ControlLogix trigger and writeback.

## Matrox Iris GTX

Replay a completed capture and feed its raw grayscale frame to calibration or
inspection. The block verifies image and result association and exposes the
camera program's judgment as a separate output. Optional live capture uses the
host's approved one-shot bridge. See the [Matrox capture guide](matrox-gtx.md).

## ROS 2 Lyrical / Fast DDS

Optional image, point-cloud and structured-data readers/publishers use a separate trusted ROS
Python worker with `rmw_fastrtps_cpp`. Offline image converters need no ROS
installation. Endpoints expose domain, discovery, QoS, queue, timeout and clock
controls; readers issue tickets only on acquisition and writers require an
explicit Enable event. See [setup, message contracts and limits](ros2.md) and
[nineteen examples](<../examples/industrial integration/ros2_fastdds/README.md>).
CameraInfo conversion and registered RGB-D validation use the existing ticket
coordinator and calibrated 3D tools. Stamped pose conversion, exact-time TF and
optional run/reset guards are described in [pose/TF contracts](ros2-poses-tf.md).
Intensity rectification with nonidentity R, raw ROI/binning and explicit output grids has an
[explicit image/optical-frame workflow](ros2-rectification.md).
Static calibration reuse is available through an explicit
[per-image binding](ros2-static-camera.md). Cross-camera depth registration,
general timing alignment beyond [two-stream ordered pairing](ros2-time-pairing.md),
GUI service/action lifecycle and robot simulation remain separate
[planned milestones](https://github.com/votecoffee/OpenCVDataflowGUI/issues/20).

## MQTT

Install Paho in the application's Python environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[mqtt]"
```

**Read MQTT message** subscribes to an MQTT 3.1.1 topic or wildcard filter
and emits one message per graph cycle. Choose JSON, UTF-8 text, or raw bytes.
**Message** includes the topic, delivered QoS, and retained flag. With no
message before the timeout, the reader waits without emitting a ticket or
trigger. Disable **Include retained** to skip retained replay on subscription.
**Continuous** keeps the subscription open between cycles. A new manual run
starts a fresh subscription.

The reader issues a normal acquisition ticket when it receives a message.
For JSON objects, **Ticket field** can take a ticket from a top-level field
such as `part_id`. Wire **Ticket** to an image source in **External** ticket
mode to use MQTT messages as acquisition triggers.

**Publish MQTT message** takes a payload and a true **Enable** input.
Set an exact topic and turn on **Write enabled**. QoS 0 reports that the
message was sent. QoS 1 and 2 wait for the broker handshake. The **Delivery**
output records the configured QoS and whether the broker acknowledged it.
When a publish outcome is uncertain, subsequent publishes are held until
flow state is reset. Check the broker or consumer before resetting.

Both blocks support TLS with broker certificate and hostname verification.
Leave **CA file** blank to use the system trust store or select a PEM CA
bundle. For username and password authentication, enter the username and
the name of the environment variable that holds the password. Set the
broker's TCP port explicitly. Payloads up to 1 MiB are accepted.

## ControlLogix

Install the optional pycomm3 driver in the application's Python environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[logix]"
```

The adapter uses explicit EtherNet/IP tag services, following the Python approach
used by OpenHMI. LogixTagRelay's implicit adapter is a separate interface for
cyclic I/O assemblies. [pycomm3 LogixDriver](https://pycomm3.readthedocs.io/en/stable/api_reference/logix_driver.html)

**Read Logix tags and trigger**

1. Configure the controller IP or CIP path, for example `192.0.2.1/0`, and
   enter the tag addresses in **Tags**. Program-scoped addresses use
   `Program:MainProgram.TagName`.
2. Optionally select a BOOL or integer **Trigger tag**. **Rising** waits for a
   low-to-high transition. **Change** emits when the value changes. Both first
   observe a baseline. **High** emits on each active poll. Without a trigger tag,
   each successful poll emits data.
3. The **Values** output contains the tag batch. **Value tag** exposes one
   address on the separate **Value** port. A numeric or string **Ticket tag**
   supplies the ticket value. Otherwise the normal source ticket settings apply.
4. Wire **Ticket** to an image source's **Ticket** input and set that source to
   **External** ticket mode to acquire only when the PLC reader emits. The
   **Trigger** output can enable the writeback for the same graph activation.

Continuous polling follows the graph execution cadence. Use a request held
until acknowledgement or a changing sequence number for reliable acquisition
when a PLC pulse could be shorter than the polling interval.

**Write Logix tag** takes one scalar value and a true **Enable** input. Select
the exact destination tag and turn on **Write enabled**. The writer checks that
the supplied scalar matches the destination's value type, performs one write,
and reports the readback. An uncertain write blocks subsequent writes in the
same runtime. Inspect the PLC value before resetting flow state. Use separate
activations or an application-level handshake when a cell needs multiple fields
updated together.

## FANUC

The online tools call the installed Windows [FANUC Workbench](https://github.com/votecoffee/FanucMCPServer)
through its JSON CLI. The Workbench profile must select the configured robot,
licensed FRRobot provider and allowed targets. Configure **Profile** and
**Robot ID** in each online block. DataflowGUI looks for Workbench 1.0.1 or
1.0.0 under the normal per-user installation directory. Set the
`OPENCV_DATAFLOW_FANUC_HOME` environment variable to select another compatible
Workbench installation.

- **Read FANUC register** accepts `R[index]` or `PR[group,index]`. It returns
  the scalar or position record and the retained reference for a later review.
- **Read FANUC current position** returns the position for the selected motion
  group, including active user-frame and user-tool numbers.
- **Read FANUC UFRAME offset** and **Read FANUC UTOOL offset** read one table
  entry by motion group and index through Workbench 1.0.1. A wired **Index**
  overrides the configured index. The blocks start disabled and return the
  raw XYZ/WPR offset and a 3D pose. UFRAME maps the named user frame to base.
  UTOOL maps the named TCP to the flange (gripper). The pose frame labels are
  configurable. A wired acquisition trigger carries its ticket to both outputs.
- **Prepare FANUC register write** takes the retained reference, a true
  **Enable** input and a typed change such as `{"type":"integer","value":42}`
  for R or `{"values":{"X":120.5}}` for an initialized Cartesian PR. It returns
  a frozen review.
- **Commit approved FANUC register write** takes a true **Enable** input and a
  separately operator-approved object with `plan_id`, `review_sha256` and
  `approved_sha256`. Workbench verifies the current review, controller target,
  preimage and readback. Use Workbench's interactive console to commit if the
  local policy requires console confirmation. If a commit is interrupted, inspect
  the retained Workbench plan and controller before resetting flow state.

### Hand–eye samples

Wire a ticketed acquisition event to **Trigger** on the FANUC position reader,
then connect **Position** to **FANUC Cartesian pose**. The latter checks the
expected user-frame and user-tool numbers and converts XYZ/WPR to a rigid pose
in millimetres using `Rz(R) Ry(P) Rx(W)`. The pose retains the acquisition
ticket. For the default gripper-to-base labels, sample the flange in UF 0 and
UT 0. For nonzero frame or tool numbers, name the measured frames explicitly.
Use the indexed reads and **Compose / invert 3D poses** to express the pose
in the gripper-to-base convention before calibration. Apply the UFRAME offset
after the measured TCP-to-UFRAME pose, and apply the inverse UTOOL offset before
it. Each read is sequential.

Capture with the robot settled so the image and sequential robot read correspond
to the same pose. Batch the resulting gripper-to-base poses and matching
target-to-camera poses by ticket for **Calibrate hand–eye**.
