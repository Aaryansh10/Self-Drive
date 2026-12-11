# Python vision, model development, and legacy tools

Source-based guide, reviewed 11 December 2026. This directory contains several generations of vision code and research/training utilities. A registered executable is not necessarily compatible with the current helpers; known issues are identified below rather than presented as working features.


## Contents

- [1. What to use this directory for](#1-what-to-use-this-directory-for)
- [2. Concepts for a new contributor](#2-concepts-for-a-new-contributor)
- [3. Directory and file guide](#3-directory-and-file-guide)
- [4. Main vision pipeline](#4-main-vision-pipeline)
- [5. Main node interfaces](#5-main-node-interfaces)
- [6. Main-node parameter reference](#6-main-node-parameter-reference)
- [7. Dependencies and installation](#7-dependencies-and-installation)
- [8. Legacy executables and known issues](#8-legacy-executables-and-known-issues)
- [9. Model development workflow](#9-model-development-workflow)
- [10. Testing and troubleshooting](#10-testing-and-troubleshooting)

## 1. What to use this directory for

The primary `vision` executable runs HydraNet with PyTorch, cleans/ thins lane masks, projects road pixels to ground coordinates, and publishes detections and clouds. The integrated simulation stack currently starts `vision_cpp`, the C++/TensorRT alternative, instead.

This directory remains important for model architecture, training/checkpoint handling, Python experimentation, ONNX export dependencies and older debugging tools. It is not required to run alongside C++ vision. Running both on the same topics creates conflicting perception sources.

| Executable | Entry point | Current role/status |
|---|---|---|
| `vision` | `vision_py.vision:main` | Main PyTorch cloud/detection pipeline; CUDA required |
| `vision_cv` | `vision_py.vision_cv:main` | HSV-color prototype; different output topics and integration defects |
| `vision_debug` | `vision_py.vision_debug:main` | Legacy centerline/overlay debugger; currently imports a removed helper |
| `model_output` | `vision_py.model_output:main` | Overlay/video recorder; currently has a malformed parameter lookup |

The existing README says main vision publishes centerline paths. The current `vision.py` does not: centerlines are generated downstream by `path_generation_cpp` from accumulated skeleton maps. Retained `centerline.py`/debug code is not proof that the main callback uses it.

## 2. Concepts for a new contributor

**PyTorch** represents arrays as tensors and executes neural-network operations on CPU/GPU. **Training** adjusts weights using labeled examples; **inference** uses fixed weights to predict. A **checkpoint** is serialized learned state, often with optimizer/metadata as well as model weights.

The **backbone** extracts image features at different scales, the **neck** combines scales, and task **heads** predict segmentation/detection. A segmentation map labels pixels; boxes localize objects. **NMS** removes duplicate overlapping detections using IoU, the intersection/union area ratio.

**Morphology** cleans binary masks. **Thinning** reduces a broad marking to a one-pixel skeleton. **IPM** projects a pixel onto an assumed flat road using camera intrinsics/height/pitch. **Intrinsics** (`fx,fy,cx,cy`) describe focal lengths and image principal point; extrinsics describe camera mounting. This code uses a simplified mounting model, not arbitrary TF-based ray geometry.

ROS **topics** carry streams, **nodes** run processing, **parameters** configure nodes, and **headers** carry acquisition time/frame identity. **QoS** determines delivery compatibility; sensor streams generally prioritize fresh best-effort observations. Every stage must agree on pixel sizes, units, frame axes and timestamps.

## 3. Directory and file guide

### Runtime/package files

| File | Purpose |
|---|---|
| `setup.py` | Discovers Python packages, registers four executables, includes package `*.pt` data |
| `setup.cfg` | Places executable scripts under the ROS package lib directory |
| `package.xml` | ROS manifest; currently incomplete for actual Python imports |
| `resource/vision_py` | ament package-index marker |
| `vision_py/__init__.py` | Python package marker |
| `vision_py/vision.py` | Main parameters, model setup, callbacks, profiler, cloud/detection output |
| `vision_py/model_helpers.py` | Input normalization, checkpoint loading, box decoding/NMS, NumPy/OpenCV mask cleanup |
| `vision_py/thinning.py` | Zhang–Suen thinning variants, lookup tables, fused/graph paths, skeleton ordering |
| `vision_py/ipm.py` | NumPy and torch pixel-to-ground projection implementations |
| `vision_py/centerline.py` | Older torch-based centerline generator with width/temporal memory and smoothing |
| `vision_py/centerline_debug.py` | Instrumented generator and RViz stage markers |
| `vision_py/vision_debug.py` | Older live-debug node wrapper, overlay and `cl.*` parameter updates |
| `vision_py/vision_cv.py` | HSV alternative producing road clouds only |
| `vision_py/hsv_masking.py` | Fixed HSV thresholds, contour cleanup, stop-line aspect-ratio extraction |
| `vision_py/model_output.py` | Independent inference overlay/video recording tool |
| `test/test_copyright.py`, `test_flake8.py`, `test_pep257.py` | Copyright/style/docstring tests; not model/geometry correctness tests |
| `utils/compute_roi.py` | Calculates an IPM/map visibility ROI from hardcoded camera settings |
| `utils/hsv_trackbar.py`, `hsv_test.py` | Interactive HSV experimentation; inspect image paths and GUI requirements |
| `utils/image.png` | Local sample image for utilities |

### Model implementations: two locations

Runtime imports `vision_py.architectures.hydra_net.model`, whose source is under `vision_py/architectures/hydra_net/`. Another model tree exists under top-level `architectures/`. Training scripts use several different import/path conventions. They are distinct files and can drift.

Both families contain these names:

| File | Responsibility |
|---|---|
| `model.py` | HydraNet assembly, variants, forward output dictionary, optional sign head |
| `backbone.py` | Hierarchical feature extraction |
| `neck.py` | Multiscale feature combination |
| `heads.py` | Segmentation, object detection and ROI-based sign-authenticity heads |
| `modules.py` | Reusable convolution/normalization/activation and network blocks |
| `utils.py` | Detection grid/box decoding utilities |
| `test.py` | Model inspection/smoke/timing script; not a ROS integration suite |
| `__init__.py` files | Python import/package boundaries |

Before editing architecture, print `vision_py.architectures.hydra_net.model.__file__` in the environment used for export/runtime. A model trained with the other copy is not automatically compatible just because the class has the same name.

`vision_py/architectures/RMT-PPAD/` is an experimental model family, not selected by the four ROS entry points. `GCA.py` contains attention-related components, `Task_heads.py` task heads, `RMT_ppad_phase_1.py` and `RMT ppad.py` model experiments, and `train loop.py` training experimentation. Treat these as research sources requiring independent import/dependency/shape validation; filenames containing spaces/hyphens are not ordinary dotted Python module names.

### Training/data tools

The populated training scripts are in `architectures/hydra_net/training_scripts/`. The runtime model subtree's `training_scripts/` contains package/README stubs, not the same complete trainer collection.

| File | Intended job |
|---|---|
| `bdd_dataset_loader.py` | BDD dataset image/label loading and normalization |
| `sim_dataset_loader.py` | Simulation dataset/annotation loading and task targets |
| `convert_resolution.py` | Resize images/masks and scale detection annotations |
| `Check_labels.py` | Visual annotation inspection |
| `pretrain_bdd.py` | BDD pretraining entry point |
| `finetune_sim.py` | Adapt model on simulation data; inspect duplicate/mixed imports before use |
| `pretrain_losses.py` | Classification/box/segmentation and multitask loss functions |
| `target_assigner.py` | Match ground-truth objects to detection prediction points |
| `eval_utils.py` | Shared decoding and evaluation helpers |
| `Evaluate.py` | Dataset evaluation/visualization path |
| `evaluate_sim.py` | Simulation evaluation path |
| `benchmark_inference.py` | Model inference timing |
| `sign_labeling.py` | Interactive sign-annotation preparation |
| `train_sign_head.py` | Sign-head training-related dataset/augmentation code; inspect completeness/entry point before treating as a turnkey trainer |
| `README.md`, `__init__.py` | Existing workflow notes and package marker |
| `Sim_Data/images/`, `Sim_Data/labels/` | Image/JSON training samples; repeated data files are samples, not separate code modules |

Some older README commands refer to `resize_bdd100k.py`, while the present file is `convert_resolution.py`. Use the actual script's parser/source. These tools are not installed as ROS console scripts by `setup.py`.

## 4. Main vision pipeline

### Initialization

`Vision` creates node `vision`, reads parameters, builds HydraNet, loads weights, sets `self.device='cuda'`, enters evaluation mode, optionally uses FP16 and channels-last layout, and warms up. **There is no automatic CPU fallback in this main executable.** It sets cuDNN benchmark mode for repeated shapes.

The image subscriber uses best-effort depth 1 to avoid processing a queue of old images. CameraInfo/IMU supply calibration/pitch. The first CameraInfo is cached and that subscription is removed. No images are processed before calibration is received.

### Per frame

1. Preserve image acquisition stamp and set the output ground-frame header.
2. Convert ROS image to BGR with cv_bridge.
3. Normalize/format through `preprocess`, run the network under inference mode.
4. Decode object scores/boxes and apply class-aware NMS.
5. Take segmentation argmax: 1 white, 2 yellow, 3 stop line.
6. Download class map; clean masks using OpenCV, optionally with a small ThreadPoolExecutor.
7. Subsample masks, crop off upper rows for lane thinning, thin white/yellow jointly on the GPU, and download/order skeleton pixels.
8. Extract the nearest stop-line pixel in each image column.
9. Project retained pixels to ground using NumPy IPM.
10. Publish three clouds and a DetectionArray with class/score/box fields.

This differs from C++ vision, which publishes all cleaned white/yellow pixels and skeletonizes **accumulated maps** downstream. Sparse Python skeleton clouds may need different mapper evidence/support tuning; identical topic names do not imply identical sampling density.

### Shapes and calibration

`preprocess()` normalizes the actual incoming image; it does not generally resize it to the `input_height/input_width` parameters. Those values also affect warmup/thinning setup and box clipping. Keep camera shape consistent with the configured shape, or implement explicit resizing and corresponding box/intrinsics scaling together.

CameraInfo values are cached directly. IPM assumes flat ground, known camera height/pitch, current IMU pitch, and fixed `cam_x=0.02` m helper offset. Points outside the angular/range gate are rejected; output is `(x forward, y left, z=0)`. Latest pitch is not acquisition-time synchronized and has no stale-IMU gate.

### Model architecture and signs

HydraNet returns `lane_logits` and a detection dictionary. It can optionally compute `sign_logits` when passed sign boxes. The current ROS callback calls `model(x)` without those boxes and does not publish a sign-head result. Do not assume training an authenticity head automatically enables runtime classification.

The main Python node does not run C++ Tesseract OCR either. Authenticity fields remain unfilled by this producer. Downstream behavior must be validated against the actual message fields, not a model feature that is unused in the callback.

## 5. Main node interfaces

| Interface | Default topic/type | Contract |
|---|---|---|
| Image | `/zed_node/monocamera/image_raw`, Image | cv_bridge converts to BGR; shape must match configured processing assumptions |
| Calibration | `/zed_node/monocamera/camera_info`, CameraInfo | First K cached |
| Pitch | `/imu`, Imu | Latest quaternion-derived pitch |
| White/yellow/stop outputs | `/pc_whitelane`, `/pc_yellowlane`, `/pc_stopline`, PointCloud2 | Same image stamp, ground frame, float32 XYZ, z=0 |
| Detections | `/detections`, DetectionArray | Image boxes/class/confidence, not depth/track IDs |

White/yellow are ordered skeleton-derived points in this implementation. Stop output uses per-column leading edges. Empty clouds are valid observations. Raw detections do not establish valid distance, in-lane classification, or persistent object identity; fusion/filter/memory enrich those later.

The complete field contract and current producer differences are in [vision_interfaces](../vision_interfaces/DOCUMENTATION.md).

## 6. Main-node parameter reference

Restart after changing parameters unless a specific node implements dynamic updates. The main node does not rebuild its model/geometry from arbitrary live parameter changes.

| Parameter(s) | Default(s) | Meaning |
|---|---|---|
| `image_topic`, `cam_info_topic`, `imu_topic` | `/zed_node/monocamera/image_raw`, `/zed_node/monocamera/camera_info`, `/imu` | Inputs |
| `pc_whitelane_topic`, `pc_yellowlane_topic`, `pc_stopline_topic` | `/pc_whitelane`, `/pc_yellowlane`, `/pc_stopline` | Outputs |
| `detections_topic` | `/detections` | Raw detection output |
| `ground_frame` | `link_base` | Projected coordinate frame label |
| `subsample_step` | 1 | Mask stride; changes density/processing shape |
| `cam_pitch`, `cam_height` | 0.4 rad, 1.606 m | Camera-ground geometry |
| `max_range` | 8.0 m | IPM cutoff |
| `weights` | `architectures/hydra_net/sim_finetuned.pt` relative to runtime module | Checkpoint path; verify installed artifact exists |
| `model_variant` | `base` | Architecture variant |
| `use_fp16`, `channels_last` | true, true | GPU precision/layout choices |
| `input_height`, `input_width` | 544, 960 | Expected processing shape; not an automatic resize contract |
| `num_seg_classes`, `num_obj_classes` | 4, 5 | Declared class counts; builder/head/postprocessor must agree |
| `class_names` | barrel, tyre, pothole, sign, pedestrian | Label ordering |
| `score_thresh`, `nms_iou`, `max_detections` | 0.35, 0.5, 50 | Detection selection |
| `mask_alpha` | 0.45 | Legacy overlay-related setting; main callback does not publish an overlay |
| `thin_row_start` | 160 | Full-image row above which lane thinning is skipped |
| `thin_cuda_graph`, `fused_thinning` | true, true | Thinning graph/compiled optimization paths |
| `cpu_threads` | 3 | Parallel OpenCV mask cleanup; ≤1 uses serial path |
| `profile_timing`, `profile_period` | true, 50 | Stage profiler configuration |
| `use_sim_time` | ROS default false | Match simulator `/clock` |

Mask-cleaning defaults in `model_helpers.clean_mask_np` are `open_k=3`, `close_k=5`, `min_area=150`, `min_perimeter=50`; the main node does not expose them as ROS parameters. Mean/std normalization arrays are fixed helper values, unlike C++'s configurable normalization parameters. Re-derive `thin_row_start` if camera geometry/range changes; a stale crop can remove valid road pixels.

The profiler synchronizes CUDA at marks to attribute GPU work to stages. This instrumentation changes timing. Benchmark both with profiling on for diagnosis and off for deployment behavior.

## 7. Dependencies and installation

Runtime imports require `rclpy`, sensor/std/vision messages, `cv_bridge`, NumPy, PyTorch with CUDA support, torchvision (including its compiled NMS/ROI operations), and OpenCV. Thinning's optimized paths additionally depend on a compatible torch compiler/CUDA-graph environment. The main executable assumes GPU availability.

Model training/evaluation tools additionally use Pillow, tqdm, dataset annotations/loaders, and script-specific libraries. Debug markers need `visualization_msgs`, `geometry_msgs`, and `rcl_interfaces`. Style tests need pytest and the ament copyright/flake8/pep257 Python packages. Export through `vision_cpp` additionally requires ONNX tooling. Research files may have other imports: inspect the specific entry point rather than installing arbitrary packages to satisfy all experiments.

`package.xml` currently lists `rclcpp`, `std_msgs`, and `vision_interfaces`, but omits several actual Python/ROS runtime dependencies. `setup.py` has only `setuptools` in `install_requires`. Therefore `colcon build` or `pip install` of this package alone does not provision the full environment. The manifest needs explicit dependency cleanup for reproducible installation.

Use a Python environment compatible with the sourced ROS installation and its cv_bridge/message extensions. Record Python, torch, torchvision, CUDA, OpenCV and NumPy versions. A mismatched torchvision build can import yet fail when its compiled operators run.

```bash
# From Self-Drive
source /opt/ros/humble/setup.bash
colcon build --packages-up-to vision_py
source install/setup.bash
python3 -c "import rclpy, cv_bridge, numpy, torch, torchvision; print(torch.cuda.is_available())"
python3 -c "import vision_py.architectures.hydra_net.model as m; print(m.__file__)"
ros2 pkg executables vision_py

ros2 run vision_py vision --ros-args \
  -p weights:=/path/to/sim_finetuned.pt \
  -p use_sim_time:=true
```

Replace the checkpoint placeholder. Source the workspace in every terminal. No launch/config profile is installed by this package. Python source changes need installation visibility (rebuild or your existing symlink-install workflow); do not assume a running process reloads edits.

## 8. Legacy executables and known issues

### vision_cv: classical color prototype

HSV means hue/saturation/value, a color representation useful for thresholding. The helper blurs the BGR image, thresholds white/yellow ranges, performs morphology, rejects small/round contours, and identifies wide white contours as stop lines. Its constants are white `[0,0,235]..[179,16,255]`, yellow `[24,45,0]..[45,255,255]`, minimum area 50, white/yellow maximum circularities 0.3/0.7, and stop-line minimum aspect ratio 5.0. These are hardcoded, lighting-dependent heuristics.

This node declares only `subsample_step=1`, `cam_pitch=0.4`, `cam_height=1.606` plus standard ROS parameters. Inputs are hardcoded ZED camera/CameraInfo and `/imu`; output names are `/pc/white_lane`, `/pc/yellow_lane`, `/pc/stop_line`. It publishes no object detections or centerline paths.

Known issues: its cloud header is initialized with frame but not updated with image timestamp; its slice assignment for subsampling can mismatch shapes for step>1; it calls the NumPy IPM helper without overriding that helper's default 15 m range. Merely remapping its cloud topics into the mapper does not fix timestamp/geometry compatibility. Repair and test before treating it as a drop-in replacement.

### vision_debug: historical debugging path

It imports `clean_mask` from `model_helpers`, but the current helper defines `clean_mask_np` instead. This is an import-level incompatibility. Its inherited-method/publisher assumptions also reflect the old in-node centerline pipeline. Fixing only the import may not fully restore it.

Its intended additional parameters are `debug_enable=true`, `debug_overlay=true`, `debug_prefix='/cl_debug'`, and `cl.<generator-setting>` values from `CL_DEFAULTS`. It creates stage MarkerArray topics and a segmentation overlay. Structural centerline parameter changes rebuild generator state; other supported changes apply live. Until compatibility is repaired, use the current C++ path-generation tests and RViz path/map topics for debugging.

The retained Python `CenterlineGenerator` has broadly the parameters documented in [path_generation_cpp](../path_generation_cpp/DOCUMENTATION.md), but its `centerline_ema_alpha` defaults to 0.4 and it keeps robot-relative temporal memory. It also has `device`, optional normal-blend bounds, and an explicitly unused `max_sg_window_size`. These are library constructor arguments, not active parameters of the main `vision` node.

### model_output: historical recorder

The constructor currently looks up a malformed parameter name containing embedded `weights_path = ...` text rather than `num_obj_classes`. Repair that lookup before relying on the executable. It separately supports a CPU/CUDA `device` choice, unlike main `vision`.

Declared settings: `image_topic`, `output_topic=/hydranet/overlay`, `output_path=hydranet_output.mp4`, `fps=30`, `fourcc=mp4v`, machine-specific `weights`, `variant=base`, auto `device`, `input_height=544`, `input_width=960`, `num_seg_classes=4`, `num_obj_classes=5`, `class_names=['']`, `score_thresh=0.35`, `nms_iou=0.5`, `max_dets=100`, `mask_alpha=0.45`, `use_fp16=false`, and ImageNet `mean/std` arrays. It is not the same parameter schema as main vision. The current C++ recorder is an alternative after building `vision_cpp`.

## 9. Model development workflow

1. **Choose the imported architecture.** Resolve duplicate model trees and record the actual module path and variant.
2. **Audit labels.** Segmentation IDs, object classes, box coordinate convention and image resize must match training/runtime. Resize masks with nearest-neighbor interpolation to preserve discrete labels; scale boxes consistently.
3. **Split data.** Separate training/validation/test scenes so near-identical course frames do not leak across splits. Document class balance and sign-decoy labels.
4. **Verify one batch.** Inspect images, masks, boxes, shapes and losses before launching long training. A decreasing loss does not prove annotation correctness.
5. **Train/evaluate.** Use the actual script parser/source for arguments and dataset paths. Several training imports are inconsistent/duplicated; run an import/help smoke check before assuming the old README command works.
6. **Save provenance.** Architecture commit, checkpoint, class order, normalization, image size, training settings and held-out metrics belong together.
7. **Validate ROS inference.** Compare fixed-image outputs and real camera timing; confirm field semantics downstream.
8. **Export for C++.** Use `../vision_cpp/scripts/export_onnx.py`, compare outputs, rebuild/version the TensorRT engine, and repeat geometry/sign-contract tests.

The optional learned sign head and C++ OCR are different mechanisms. Decide which supplies the runtime authenticity contract; do not assume the four-output ONNX export includes the optional sign head (it exports segmentation, class logits, centerness and boxes).

## 10. Testing and troubleshooting

Existing package tests check style/licensing/docstrings, not perception behavior:

```bash
colcon test --packages-select vision_py --event-handlers console_direct+
colcon test-result --verbose
```

For correctness, add small deterministic fixtures for mask cleanup, thinning connectivity, skeleton ordering, NumPy/torch IPM agreement, box scaling/NMS, checkpoint loading, and empty inputs. Test several pitches and off-center pixels; a single image-center point cannot detect a lateral-axis sign error.

Next replay known images with fixed calibration/IMU and inspect timestamp/frame, mask classes, box coordinates and cloud geometry. Compare Python and C++ behavior while accounting for their different lane sampling and OCR. Finally run the downstream mapping/path tests and a controlled simulation segment. This documentation task did not run model training, GPU inference or the full simulation.

| Problem | Likely cause/check |
|---|---|
| CUDA unavailable | Main node hardcodes CUDA; provision compatible torch/driver/GPU |
| Missing module after colcon build | Runtime dependencies absent from packaging; wrong Python environment |
| Missing/unexpected checkpoint keys | Wrong model copy/variant/class head; inspect loader warnings |
| No outputs | CameraInfo gate, topics/QoS, inference exception |
| Wrong point distances | Camera shape/intrinsics, pitch/height, thinning crop, IPM assumptions |
| No centerline topics | Main Python node no longer publishes paths; run downstream generator |
| Debug import error | Removed `clean_mask` helper and old parent assumptions |
| Recorder startup failure | Malformed parameter lookup |
| Mapper cannot use HSV clouds | Timestamp/frame/topic mismatch; repair prototype contract |
| Slow callback | GPU synchronization profiler, CPU cleanup, thinning compile/warmup, GPU contention |

Keep logs and representative inputs with every change. Prefer repairing isolated helper contracts and writing tests over tuning several thresholds at once. Integration references: [C++ vision](../vision_cpp/DOCUMENTATION.md), [message fields](../vision_interfaces/DOCUMENTATION.md), [mapping](../mapping_cpp/DOCUMENTATION.md), and [functional tests](../../docs/BEHAVIOR_TREE_FUNCTION_TEST_GUIDE.md).
