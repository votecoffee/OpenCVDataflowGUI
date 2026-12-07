# Datasets for future examples

Start with real captures for application demos. Use the annotation type to
choose a source. Image-level labels support classification and validation
sets, boxes support detection scoring, masks support segmentation scoring,
and calibrated depth and poses support metric 3D checks.

The licenses below apply to the identified data release or subset. Record the
exact version, original archive members, creator credit, file hashes, and
changes when choosing files for a public example. Publish a small documented
subset under the [example data policy](../examples/README.md#image-policy).
Use the [bundled image source records](../examples/assets/photograph-sources.md)
to trace material already in the repository.

## Industrial inspection and warehouse robotics

| Dataset | Capture and annotations | Example uses | Data license | Publisher and access |
| --- | --- | --- | --- | --- |
| ARMBench | Real warehouse pick-and-place. More than 50,000 segmentation images with instance masks. The image defect task lists 13,303 defect images and 100,000 no-defect images. Amazon's overview lists 19,000+ defect images. | Cluttered-tote segmentation, multi-pick decisions, and package damage. Keep views of the same pick together when splitting a validation set. Start with the publisher's tiny sample for a small replay. | CC BY 4.0. Sample code is separately Apache-2.0. | [Task counts](https://www.armbench.com/defects.html) · [overview](https://www.armbench.com/) · [segmentation](https://huggingface.co/datasets/amazon/armbench-segmentation) · [image defects and sample](https://huggingface.co/datasets/amazon/armbench-defect-image) · [code](https://github.com/amzn/armbench) · [existing example source record](<../examples/Simple Plugins/reference_inspect/armbench_tote/SOURCES.md>) |
| SDNET2018 | 56,092 real concrete image patches with cracked/uncracked labels from bridge decks, walls, and pavement. | Crack enhancement and image-level rejection under shadows, stains, and rough surfaces. Use separate pixel annotations for crack-width or mask scoring. | CC BY 4.0 | [Utah State University release](https://digitalcommons.usu.edu/all_datasets/48/) · [dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6247444/) |
| DsPCBSD+ | 10,259 production AOI images and 20,276 boxes across nine PCB surface defect classes. | Inspect post-etching shorts, opens, conductor scratches, spurs, and foreign material. | CC BY 4.0 | [Author's Figshare release](https://doi.org/10.6084/m9.figshare.24970329) |
| PCB-IND | 4,789 unique inline AOI images with 5,932 defect boxes. COCO, YOLO, and PASCAL VOC exports contain the same images. | Detect etching-stage PCB defects and check localization under uneven illumination and real class imbalance. | CC BY 4.0 | [Data descriptor](https://www.nature.com/articles/s41597-026-07684-4) · [release DOI](https://doi.org/10.5281/zenodo.19723114) |
| Visual Anomaly (VisA) | 10,821 images, including 9,621 normal and 1,200 anomalous images across 12 object classes. Includes image-level labels and pixel masks. | PCB comparison, anomaly masks, and false-reject checks across materials and object categories. | CC BY 4.0 | [Publisher distribution](https://registry.opendata.aws/visa/) · [SPot-the-Difference project](https://github.com/amazon-science/spot-diff) · [existing PCB example](../examples/applications/pcb_outline/README.md) |
| Weld bead images and masks | Real weld images and paired segmentation masks. | Compare traced bead edges and pixel widths to the supplied mask. Use independent calibration for physical widths. | MIT | [Hyun Soo Kim's Figshare release](https://doi.org/10.6084/m9.figshare.25904014.v1) · [registered license metadata](https://api.datacite.org/dois/10.6084/m9.figshare.25904014.v1) · [existing example source record](<../examples/Simple Plugins/path_width/weld_bead/SOURCES.md>) |
| Synthetic Industrial Material Defect Dataset | About 5,000 SDXL-generated images with material and defect class labels, including scratches, cracks, stains, and dents. | Controlled classifier and validation-set demos. Use real captures when evaluating performance on a production surface. | MIT, as declared on the publisher's dataset card | [Dataset card](https://huggingface.co/datasets/himanshu1257/industrial-defect-dataset) |

## Barcode and OCR inputs

| Dataset | Capture and annotations | Example uses | Data license | Publisher and access |
| --- | --- | --- | --- | --- |
| Dynamsoft UPS Synthetic Shipping Labels | 18 unique synthetic label designs with Code 128 and MaxiCode ground truth in JSON. The existing example uses photographed labels. | Multi-code decode, perspective correction, and decoded-value checks against reference text. | CC BY 4.0 for this subset | [Publisher subset](https://github.com/Dynamsoft/datasets-from-dynamsoft/tree/ba77c0c64aedddb4553c91ca7e9db46e1ab86af7/UPS-Synthetic-Labels) · [existing example and attribution](../examples/applications/shipping_label_barcodes/README.md) |

Dynamsoft also catalogs skewed Data Matrix and mixed-symbology photos.
Check terms for each selected subset before reuse. [Barcode collection](https://github.com/Dynamsoft/datasets-from-dynamsoft)

## RGB-D, calibration and point clouds

| Dataset | Capture and annotations | Example uses | Data license | Publisher and access |
| --- | --- | --- | --- | --- |
| T-LESS | Real RGB-D of 30 textureless industrial objects with object models and 6D pose annotations. | Tray localization, pose ambiguity, occlusion tests, and depth-to-cloud inspection. | CC BY 4.0 | [Project](https://cmp.felk.cvut.cz/t-less/) · [BOP release](https://bop.felk.cvut.cz/datasets/#T-LESS) · [existing depth fixture](../examples/assets/showcase/SOURCES.md#t-less-measured-rgb-d) |
| YCB Object and Model Set | RGB-D scans, point clouds, and meshes for common manipulation objects. | Point-cloud alignment, model rendering, and repeatable reference geometry. | CC BY 4.0 | [Publisher release](https://ycb-benchmarks.s3.amazonaws.com/index.html) |
| TUM RGB-D SLAM Benchmark | Recorded timestamped color/depth sequences and camera trajectories. | Replay camera motion, track features, measure stabilization, and compare registration to the reference trajectory. | CC BY 4.0 unless the sequence specifies other terms | [Publisher and licenses](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) · [existing replay](<../examples/opencv tools/recorded_camera_stabilization/README.md>) |
| Accurate Structured Light Scanning Simulation | Physical HDR scans, raw/processed calibration, and simulated projected patterns with reference meshes and depth. | Decode a calibrated Gray-code or phase sequence. Compare reconstructed depth and point clouds against synthetic ground truth. | CC BY 4.0 for the datasets. The seven colored/textured source models have separate terms. | [Project, releases, and licenses](https://geometryprocessing.github.io/scanner-sim/) |
| 3DLF-Scan v1 | Multi-sensor turntable scans with RGB, sparse and dense depth, masks, point clouds, metric poses, and calibration. | Sparse-to-dense depth, cross-sensor registration, and pose-aware fusion on calibrated views. | CC BY 4.0 for v1 | [Mendeley Data release](https://data.mendeley.com/datasets/ngvgpsvd8b/1) |

## Labeled medical volumes

| Dataset | Capture and annotations | Example uses | Data license | Publisher and access |
| --- | --- | --- | --- | --- |
| Medical Segmentation Decathlon | Ten CT/MRI segmentation tasks with research labels, including hippocampus MRI. | SimpleITK physical-grid handling, volume label measurements, and overlap checks. | CC BY-SA 4.0 | [Publisher distribution](https://registry.opendata.aws/msd/) · [existing Hippocampus subset](<../examples/SimpleITK Tools/assets/msd_hippocampus/README.md>) |
| PROTEAS brain metastases MRI | Real baseline and follow-up MRI with multiple contrasts, shared-space series and reference segmentations. | Controlled physical shift recovery and held-out label Dice across contrasts or visits. Report overlap between original visit masks separately. | CC BY 4.0 | [Dataset release](https://doi.org/10.5281/zenodo.23171182) · [Data descriptor](https://doi.org/10.1038/s41597-025-06131-0) · [Runnable P40 crops](<../examples/SimpleITK Tools/proteas_benchmark/README.md>) |

## Labeled microscopy images

| Dataset | Capture and annotations | Example uses | Data license | Publisher and access |
| --- | --- | --- | --- | --- |
| BBBC039v1 | 200 grayscale fluorescence fields of human U2OS nuclei, with manual instance masks and published split membership. | Nuclei detection, counting, and instance overlap measurements. | CC0 1.0 | [Broad Bioimage Benchmark Collection](https://bbbc.broadinstitute.org/BBBC039) · [Cellpose example crop](<../examples/Optional packages/Cellpose/README.md>) |

## Discovery indexes

Use these to find promising sources and follow their links to the original
publisher or release for the file-level terms.

- Broad industrial inventory with imagery and process-data leads. [Awesome Industrial Datasets](https://github.com/jonathanwvd/awesome-industrial-datasets)
- Defect and surface-inspection bibliography with research-use collections. [Industrial Surface Inspection Datasets](https://github.com/donrax/industrial-surface-inspection-datasets)
- Manufacturing datasets searchable by annotations, modality, and listed license. [Dataset Ninja Manufacturing](https://datasetninja.com/category/manufacturing)
- RGB-D, object models, masks, and 6D pose benchmarks with dataset-specific terms. [BOP dataset directory](https://bop.felk.cvut.cz/datasets/)
