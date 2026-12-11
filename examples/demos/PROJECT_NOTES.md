# demos project notes

Use the project link to locate the saved graph. The note identifies what the
graph inspects, measures or demonstrates and what result to review.

| Project | Inspects or measures | Purpose and expected result |
| --- | --- | --- |
| [demo/demo.json](<demo/demo.json>) | One large PCB foreground outline in a VisA photograph | Trace the original image through grayscale, blur and threshold. In Find contours, expect one large contour and inspect its result image. |
| [image_set_workspace/image_set_workspace.json](<image_set_workspace/image_set_workspace.json>) | A group of real tote photographs with image-set tickets | Run the set and confirm each image keeps its own result and verdict in the filmstrip. |
| [object_collections/object_collections.json](<object_collections/object_collections.json>) | Real warehouse inventory · Inspect structured object collections | Compare their output collections with Ranked parts to see filtering, stable ordering and the resulting image overlay. |
| [overlay_result_graphics/overlay_result_graphics.json](<overlay_result_graphics/overlay_result_graphics.json>) | Real VisA PCB photograph · Compose and choose result graphics | Compare the original color image with the chosen overlay. |
| [regions/regions.json](<regions/regions.json>) | Real VisA PCB photograph · Editable inspection regions | Compare Measure left PCB area with Blur only inside circle. |
| [rgbd_cloud/rgbd_cloud.json](<rgbd_cloud/rgbd_cloud.json>) | Measured T-LESS RGB-D data with the publisher's camera intrinsics | Project the depth samples into a point cloud and inspect the geometry and color alignment in Flyaround. |
| [sequence_memory/sequence_memory.json](<sequence_memory/sequence_memory.json>) | Real TUM camera frames · Sequence memory and warmup | Compare Running background subtraction, Farneback optical flow, Track points (Lucas-Kanade) and Image memory / trained reference. |
| [starter_inspection/starter_inspection.json](<starter_inspection/starter_inspection.json>) | Real VisA PCB photograph · Follow and edit a small inspection | Trace the image connections from Real VisA PCB photograph through Inspection ROI, Grayscale, Remove noise, Segment parts and Clean mask. |
| [validation_images/validation_images.json](<validation_images/validation_images.json>) | Real tote photographs · Validate a program against expected results | Inspect the score/report and compare each observed ticket verdict with its expectation. |
