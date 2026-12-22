# Documentation map

## Plan, build and review an application

| Task | Start here |
| --- | --- |
| Install and make a first graph | [README](../README.md), [workflow guide](workflow-guide.md) |
| Work with a coding chat | [Assistant development](assistant-development.md), [application skill](../skills/opencv-dataflow-apps/SKILL.md) |
| Discover blocks and automate saved projects | [JSON/Python API](../skills/opencv-dataflow-apps/references/api.md) |
| Read or save organized compressed PCD | [Point-cloud interchange](vision-3d.md#point-cloud-file-interchange), [measured RGB-D example](../examples/applications/rgbd_archive_review/README.md) |
| Define requirements, inputs and acceptance checks | [Application plan template](application-plan-template.md) |
| Find runnable projects and image rights | [Example catalog](../examples/README.md) |
| Check implemented tools and remaining work | [Coverage](opencv-coverage.md), [checklist](vision-coverage-checklist.md), [roadmap](roadmap.md) |
| Look up controls and native bindings | [Block parameters](block-parameters.md), [binding inventory](opencv-bindings.tsv) |

## Find a tool by task, block ID or native API

Search [Block parameters](block-parameters.md) by the exact block ID for its
inputs, defaults, enum choices and declared limits. Search the
[OpenCV scope map](opencv-scope-map.md) by native callable to find the relevant
checklist item. Use the live catalog to confirm which blocks the selected
environment provides.

Run these commands from the checkout in the application Python environment.

```powershell
python -m opencv_dataflow.assistant_cli catalog --query "Verify saved color correction"
python -m opencv_dataflow.assistant_cli describe calibration.verify_ccm
python -m opencv_dataflow.assistant_cli examples --root . --query "saved color correction profile"
```

Use the example note to check what the graph measures and what result to review.
The [API reference](../skills/opencv-dataflow-apps/references/api.md) documents
the JSON output, including ports and example metadata. Optional providers can
appear in the catalog before their packages are loaded.

## Runtime and extension contracts

| Topic | Reference |
| --- | --- |
| Blocks, persistence, errors, conversions and scheduling | [Architecture](architecture.md) |
| Portable Windows editor and build instructions | [Windows package](windows-portable.md) |
| Windows operator window, bounded execution, deployment and SQLite ticket history | [Operator runtime](operator-runtime.md) |
| Program startup/run/shutdown scripts and owned ROS/external services | [Program lifecycle](program-lifecycle.md) |
| Reusable subgraphs and interfaces | [ToolBlocks](toolblocks.md) |
| Custom Python blocks | [Plugin skill](../skills/opencv-dataflow-plugins/SKILL.md), [plugin contract](../skills/opencv-dataflow-plugins/references/plugin-contract.md) |
| Plugin API and saved block version checks | [Plugin compatibility](plugin-compatibility.md) |
| Automatic Simple Plugin loading, versions and recorded sources | [Simple Plugins](simple-plugin-loading.md) |
| Dialogs, captures and worker training | [Plugin dialogs](plugin-dialogs.md) |
| HDR brackets, rejected motion and measured-versus-review support | [HDR motion](hdr-motion.md) |
| Unordered rotating views, explicit camera refinement, reserved validation and source-point mapping | [Rotating panoramas](rotating-panorama.md) |
| Neighboring-frame border fills, review images and unchanged measured support | [Stabilization border fills](stabilization-fill.md) |
| Conditional single-image motion PSF estimates and qualified Wiener restoration | [Motion blur estimation](blur-estimation.md) |
| Pixel formats, high-depth images and raw pixel sampling | [Image formats](image-formats.md), [pixel probe](image-formats.md#sample-a-stored-pixel) |
| Ordered multipage buffers, typed page metadata and decode limits | [Multipage TIFF in memory](multipage-memory.md) |
| Random TIFF pages, bounded LRU caching and snapshot refresh | [On-demand TIFF pages](tiff-page-access.md) |
| GeoTIFF masks, projected grids and export | [Rasterio tools and measured example](geotiff.md) |
| Floating-point EXR file and memory I/O and TIFF alpha | [OpenEXR and floating-point TIFF](openexr-codecs.md) |
| Reader/encoder availability and native image page inventory | [Codec preflight](codec-preflight.md) |
| Stored optical-flow fields, native I/O and verified image-pair association | [Flow files](flow-files.md) |
| Detection association, appearance, prediction, expiry and identity metrics | [Image tracking](image-tracking.md) |
| Periodic full-frame detector scheduling, local motion and freshness | [Detector refresh tracking](refresh-tracking.md) |
| Common-pitch measured profiles, physical scale and antialiasing | [Profile resampling](profile-resampling.md) |
| Seeded MIL tracking, loss/reseed and native confidence limits | [MIL tracking](mil-tracking.md) |
| Optional native pyramid caching for Lucas–Kanade point tracking | [Setup and qualification](optical-flow-pyramid-audit.md) |
| Optional native Paillou gradients and example | [Recursive gradients](<../examples/opencv tools/recursive_gradients/README.md>) |
| Encoded video bytes, bounded FFmpeg callbacks and per-frame groups | [Video buffers](video-buffer.md) |
| Inspect a recorded sound as a calibrated time-frequency image | [WAV spectrogram](audio-spectrogram.md) |
| Video clock reliability, valid variable rate and independent timing references | [Video timing monitor](video-timing.md) |
| Requested-time frame sampling, bracket selection and native seek diagnostics | [Video at time](video-time-seeking.md) |
| Live network video, decoder ownership, deadlines and reconnect | [Network video](network-video.md) |
| Timestamp-paced files, playback policy, loop/reset and Stop/Resume | [Paced video replay](paced-video.md) |
| Requested camera settings, backend readback, decoded geometry and recorded qualification | [Capture negotiation](capture-negotiation.md) |
| Ticketed synthetic video, exact segmentation masks and transform ground truth | [Synthetic planar target](<../examples/OpenCV Python Samples/procedural_planar_video/README.md#use-it-in-your-own-graph>) |
| Author, select and reproject inspection graphics | [Inspection annotation layers](<../examples/OpenCV Python Samples/inspection_annotations/README.md#use-it-in-your-own-graph>) |
| OpenCV FileStorage pinhole calibration exchange and board poses | [FileStorage contract](vision-3d.md#exchange-fitted-pinhole-calibration), [real chessboard example](<../examples/OpenCV Python Samples/calibration_storage_roundtrip/README.md>) |
| Binary corners, endpoints and junctions with signed kernels | [Hit-or-miss morphology](hit-or-miss.md) |
| Sparse-mask contours with bounded run input and flat native polygons | [Run-linked contours](run-contours.md) |
| Template appearance support before pick clearance/ranking | [Visible support](visible-support.md) |
| Whole selections through nonlinear lens correction | [Selection remap](selection-remap.md) |
| Regions, poses, pyramids and spatial provenance | [Workflow guide](workflow-guide.md), [architecture](architecture.md) |
| Tickets, branching, batching and joins | [Control flow](control-flow.md), [input coordination](input-coordination.md) |
| Acquisition queues and memory | [Input queues](input-queues.md), [sequence memory](sequence-memory.md) |
| Per-pixel temporal noise, weighted support and paired covariance | [Temporal pixel statistics](temporal-pixel-statistics.md) |
| QR backend selection, finder controls and module/camera result grids | [QR readers](qr-backends.md), [barcode reading](barcode-reading.md) |
| Cylindrical QR labels, approximate source outlines and independent sampled modules | [Curved QR](curved-qr.md) |
| Multipart QR recovery with header/order/count/parity checks | [Structured-append QR](qr-structured-append.md) |
| Classifier calibration, confidence gates and held-out reliability | [Classifier confidence](classifier-confidence.md) |
| Detector repeatability and thresholded descriptor precision/recall | [Image feature evaluation](feature-evaluation.md) |
| Reference-based frequency gain/phase, excited bands and radial profiles | [Relative frequency response](frequency-response.md) |
| Recipes and sealed trained assets | [Recipes](recipes.md) |
| Fixed-camera lighting, position and focus monitoring | [Camera health and reference training](camera-health.md) |
| Multiview composition, native/floating blending and bounded tiles | [Multiband mosaics](multiband-mosaics.md) |
| Stable source IDs, missing views and sealed calibrated layouts | [Mosaic layout reuse](mosaic-layout-reuse.md) |
| Independent registered frames, union/common crops and source timestamps | [Registered-view replay](registered-view-replay.md) |
| Content-bound motion capture, JSON assets and no-fit clip replay | [Motion trajectories](motion-trajectory.md) |
| Blur-model checked detail reuse, change gates and target coverage | [Neighbor restoration](neighbor-restoration.md) |
| Validated row motion, rolling-shutter correction and nonlinear maps | [Rolling-shutter baseline](rolling-shutter.md) |
| Sealed clean backgrounds, first-image restoration and protected learning | [Background references](background-reference.md) |
| ROS, MQTT, PLC and robot connection status | [Connection health monitors](connection-health.md) |
| Judgments, reasons and ticket histories | [Ticket results](ticket-results.md) |
| 3D/depth/point clouds | [3D vision](vision-3d.md) |
| Camera-to-robot timing | [Hand-eye timing from recorded motion](hand-eye-motion-timing.md) |
| Clock offset and drift from paired events | [Align separate camera and robot clocks](clock-alignment.md) |
| Conveyor encoder feedback at exposure | [Resolve encoder position at image capture time](encoder-at-capture.md) |
| ML/DNN and optional dependencies | [ML](ml.md) |
| Native ALIKED/LightGlue ONNX, scores and CPU qualification | [Native matching](native-lightglue.md) |
| Native image-embedding galleries, stable IDs and checked persistence | [Native retrieval](native-embedding-index.md) |
| Per-native-call DNN layer timings, fusion controls and disabled observations | [DNN profiling](dnn-profiling.md) |
| Linear/Gaussian score decay, hard-NMS comparison and aligned detection indices | [Soft-NMS](soft-nms.md) |
| Quantized ONNX export qualification and same-image numerical/class fidelity | [Quantized inference](quantized-inference.md) |
| One learned forward with multiple image scales and independent grid metadata | [Multi-scale super-resolution](multiscale-super-resolution.md) |
| Native SuperPoint extraction, external feature tensors and learned matching | [Local features](local-features.md) |
| Learned DISK extraction, native controls and matching local weights | [DISK features](disk-features.md) |
| ALIKED presets, subpixel features, fallback/score policies and matching | [ALIKED features](aliked-features.md) |
| Saved image color palettes, descriptor vocabularies and unknown-sample inspection | [Reusable clusters](reusable-clusters.md) |
| Native neighbor classes, explicit votes/distances and unknown-image rejection | [K-nearest classification](knn-classification.md) |
| Image-descriptor PCA, persisted subspaces/revisions and held-out reconstruction | [Descriptor PCA](descriptor-pca.md) |
| Native image color/texture mixtures, density rejection and portable models | [Image mixtures](image-mixtures.md) |
| Known-good image features, covariance models and Mahalanobis outlier inspection | [Feature outliers](feature-outliers.md) |
| SIFT/ORB visual vocabularies, portable image galleries and exact retrieval | [Visual words](visual-words.md) |
| Configured landmark skeletons, multi-score heads and pretrained point suppression | [Object landmarks](object-landmarks.md) |
| Native HOG searches, portable detectors and linear image-SVM export | [HOG detection](hog-detection.md) |
| Class-aware box grouping, native spatial votes and stable detection IDs | [Spatial votes](spatial-vote-grouping.md) |
| HOG crop training, background mining and held-out full-image evaluation | [HOG detector training](hog-detector-training.md) |
| Local HAAR/LBP cascades, native stage weights and neighbor support | [Cascade detection](cascade-detection.md) |
| Measured-pose crops, per-part classifiers and parent/child source maps | [Pose crop classification](pose-crop-classification.md) |
| Continuous image-model values, checked receipts and residual reports | [Image regression](image-regression.md) |
| Known-good training, native one-class margins and sealed anomaly cutoffs | [One-class SVM](one-class-svm.md) |
| Known-good local feature banks, source-grid anomaly maps and threshold decisions | [Local anomalies](local-anomaly.md) |
| Paired exposure/blur/pose replay, localization and false-reject evaluation | [Input shifts](input-shifts.md) |
| Current instance masks, temporal IDs, ambiguity and missing-track reports | [Instance tracking](instance-tracking.md) |
| Native forest training, class votes, importance and portable checked trees | [Random forest classification](rtrees-classification.md) |
| Labeled image sets, grouped splits, confusion matrices and classifier reports | [Classifier evaluation](classifier-evaluation.md) |
| Labeled boxes, class-aware IoU matches, precision/recall/AP and detector reports | [Detector evaluation](detector-evaluation.md) |
| Explicit ONNX engine dispatch, immutable snapshots and import evidence | [ONNX engine loading](onnx-engine-loading.md) |
| Object detection heads, class-aware NMS and source box geometry | [DNN detection](object-detection.md) |
| Shared-ticket tile boxes, exact source mapping and duplicate suppression | [Tile detection fusion](tile-detection-fusion.md) |
| Oriented heads, rotated overlap and exact affine source poses | [Rotated detection](rotated-detection.md) |
| Shared-ticket segmentation tiles, overlap weights, valid coverage and source-grid decisions | [Tiled segmentation](tiled-segmentation.md) |
| Ordered rectified text crops, native CTC batches, per-read confidence and judgments | [Batch OCR](batch-ocr.md) |
| Alphabet/lexicon CTC search, exact label scores and explicit read rejection | [Constrained OCR](constrained-ocr.md) |
| Pinned learned upscaling, interpolation comparison, source grids and lost-detail checks | [Image super-resolution](super-resolution.md) |
| Same-grid ONNX restoration, bounded context tiles and independent defect/noise checks | [Learned restoration](learned-restoration.md) |
| Relative/declared metric monocular depth, source support and known-depth evaluation | [Monocular depth](monocular-depth.md) |
| Paired ONNX disparity, original pixel units, correspondence support and known stereo planes | [Learned stereo](learned-stereo.md) |
| Paired learned optical flow, original vector units, direction and content-bound motion consumers | [Learned optical flow](learned-flow.md) |
| Pinned native ViT box tracking, score/loss/reseed and sequence lifecycle | [Learned tracking](learned-tracking.md) |
| Pinned PP-OCRv3, observable maps, DB-style rectangles and source-grid text regions | [Text detection](text-detection.md) |
| Per-pixel class scores or IDs, source-grid masks, and label-map evaluation | [Semantic segmentation](semantic-segmentation.md), [VisA pixel evaluation](<../examples/OpenCV Python Samples/semantic_pixel_evaluation/README.md>) |
| Per-object masks, prototype/ROI heads, overlap and individual inspection | [Instance segmentation](instance-segmentation.md) |
| Image/point/box prompts, native mask candidates and source-grid inspection | [Prompted segmentation](prompted-segmentation.md) |
| Ordered heatmap/direct landmarks, subpixel fitting and local inspection poses | [Landmarks](landmarks.md) |
| Independent image/tensor preparation, named model inputs and ticket roles | [Multi-input inference](multi-input-inference.md) |
| Image batches, dynamic sizes, tails and ordered per-image inference results | [Batch inference](batch-inference.md) |
| Pinned ONNX model/settings bundles and execution/fallback evidence | [Model contracts](model-contracts.md) |
| PLC, robot and messaging interfaces | [Industrial integration](industrial-integration.md), [ROS 2 Lyrical / Fast DDS](ros2.md) |
| scikit-image tools | [scikit-image](scikit-image.md) |
| Medical images, physical geometry and SimpleITK | [SimpleITK](simpleitk.md), [medical roadmap](simpleitk-roadmap.md), [labeled MRI examples](<../examples/SimpleITK Tools/README.md>) |
