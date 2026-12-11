# C++ vision: camera inference, road projection, and sign OCR

Detailed source-based guide, reviewed 11 December 2026. The existing README is preserved, including its in-progress edits. This document uses the current executable's actual parameters and outputs.


## Contents

- [1. What this package does](#1-what-this-package-does)
- [2. Jargon explained](#2-jargon-explained)
- [3. Complete source map](#3-complete-source-map)
- [4. Dependencies and compatibility](#4-dependencies-and-compatibility)
- [5. Inputs, outputs, and assumptions](#5-inputs-outputs-and-assumptions)
- [6. Frame processing in detail](#6-frame-processing-in-detail)
- [7. Complete vision_node parameter reference](#7-complete-vision_node-parameter-reference)
- [8. Build, export, and run](#8-build-export-and-run)
- [9. Testing guide](#9-testing-guide)
- [10. Troubleshooting and development](#10-troubleshooting-and-development)

## 1. What this package does

`vision_cpp` turns camera images into object detections and ground-plane road-marking point clouds. It uses a neural network for image understanding, CUDA for efficient image/mask processing, TensorRT for inference, and a background OCR worker for sign text.

It does not produce lane centerline paths, track world-space obstacle IDs, compute depth for every detected box, or command the vehicle. Those jobs are downstream.

```text
Image + first CameraInfo + latest IMU pitch
                   |
         GPU resize/color/normalize
                   |
             TensorRT HydraNet
                   |
        +----------+-------------------+
        |                              |
 segmentation logits            object scores/boxes
        |                              |
 GPU masks/cleanup              threshold + CPU NMS
        |                              |
 white/yellow pixels             sign crop -> OCR worker
 stop-line leading edge                |
        |                       DetectionArray
   CPU IPM projection                  |
        |                      fusion/depth/lane/memory
  three PointCloud2 topics
        |
 mapping -> skeleton -> centerlines -> control
```

Read [mapping](../mapping_cpp/DOCUMENTATION.md), [path generation](../path_generation_cpp/DOCUMENTATION.md), [interfaces](../vision_interfaces/DOCUMENTATION.md), and [Python vision](../vision_py/DOCUMENTATION.md) to follow the rest of the chain.

## 2. Jargon explained

**Inference** means evaluating trained model weights on an image. **Segmentation** assigns a class to every pixel; **object detection** produces labeled boxes. **Logits** are raw network scores before conversion/comparison. HydraNet shares feature extraction between these tasks.

**ONNX** is the exported model graph. A **TensorRT engine** is an optimized serialized executable representation built for a compatible GPU/software environment. **FP16/FP32** mean 16/32-bit floating-point arithmetic/storage. FP16 can reduce compute/memory cost, but coordinate precision still matters.

**CUDA kernels** are functions executed in parallel on the GPU. A **CUDA graph** records a repeated sequence of GPU operations so it can be launched with less CPU overhead. **Pinned memory** is host memory suitable for efficient GPU transfers; it does not remove the transfer itself.

**NMS**, nonmaximum suppression, removes overlapping same-class boxes while retaining high-scoring detections. **IoU**, intersection over union, measures box overlap. **Morphological opening/closing** remove small noise and fill small gaps in binary masks. **Connected components** group touching foreground pixels.

**IPM**, inverse perspective mapping, intersects image rays with an assumed flat ground plane. It estimates where road pixels lie on the ground; it is not a general depth sensor. **OCR**, optical character recognition, reads text inside detected sign boxes.

## 3. Complete source map

| File(s) | Purpose |
|---|---|
| `src/vision_main.cpp` | ROS initialization and multithreaded executor |
| `include/vision_cpp/vision_node.hpp`, `src/vision_node.cpp` | Parameters, subscriptions, per-frame orchestration, messages, profiling |
| `include/vision_cpp/trt_engine.hpp`, `src/trt_engine.cpp` | Engine build/load, named tensor/shape/type validation, I/O buffers |
| `include/vision_cpp/gpu_pipeline.hpp`, `src/gpu_pipeline.cpp` | Buffer ownership, source formats, GPU operation ordering and graph capture |
| `include/vision_cpp/gpu_kernels.hpp`, `src/gpu_kernels.cu` | Preprocess, class masks, cleanup/component operations, candidates and stop edge |
| `include/vision_cpp/cuda_utils.hpp` | CUDA resource/error-handling helpers |
| `include/vision_cpp/types.hpp` | Shared host/device structs and fixed candidate/column limits |
| `include/vision_cpp/model_helpers.hpp`, `src/model_helpers.cpp` | CPU candidate selection/NMS and related helper routines |
| `include/vision_cpp/ipm.hpp`, `src/ipm.cpp` | Ground projection with per-row trigonometric tables |
| `include/vision_cpp/sign_verifier.hpp`, `src/sign_verifier.cpp` | IoU sign tracks, OCR worker, crop preprocessing, voting and debug dumps |
| `include/vision_cpp/thinning.hpp`, `src/thinning.cpp` | Legacy CPU thinning/ordering helpers; not linked into the current vision node |
| `src/build_engine.cpp` | Offline engine-builder CLI |
| `src/hydranet_recorder_node.cpp` | Independent inference/overlay/video recorder |
| `scripts/export_onnx.py` | Exports the Python model to the exact tensor contract expected by C++ |
| `config/vision.yaml` | Partial default profile for node name `vision`; includes machine-specific ONNX path |
| `test/cpu_test.cpp`, `test/cpu_test.py` | Legacy CPU ordering/IPM comparison; not registered in CMake |
| `CMakeLists.txt`, `package.xml` | C++/CUDA targets, dependencies, installed programs/config |
| `README.md` | Shorter notes and existing user edits |

Model/engine/checkpoint artifacts may be supplied locally or ignored by git. Their presence on one machine is not guaranteed by the source tree. There is no launch file in this package; the simulation stack starts `vision_node` directly.

## 4. Dependencies and compatibility

### Build/runtime C++ dependencies

The CMake file requires CMake 3.18+, a C++17/CUDA17 toolchain, `ament_cmake`, `rclcpp`, `sensor_msgs`, `std_msgs`, `vision_interfaces`, CUDA toolkit, TensorRT (`NvInfer.h`, `nvinfer`, `nvonnxparser`), OpenCV core/imgproc/videoio/imgcodecs, Threads, pkg-config, Tesseract and Leptonica development libraries.

Tesseract English trained data (`tesseract-ocr-eng` in the manifest) is needed when sign OCR is enabled. The sign library uses OpenCV even though the camera conversion/inference path avoids cv_bridge. Old statements that the entire vision node has no OpenCV dependency are no longer accurate.

An NVIDIA driver/GPU compatible with the chosen CUDA/TensorRT environment is required for this runtime. There is no CPU inference fallback in `vision_node`; disabling FP16 does not make it CPU-based. CUDA/TensorRT prerequisites are not fully expressible through the current package manifest, so a successful ROS dependency install is not enough.

The CMake GPU architecture defaults to `native` on CMake ≥3.24, otherwise 86. Override `CMAKE_CUDA_ARCHITECTURES` for the actual deployment GPU/toolchain. Do not assume an engine copied from a different GPU/TensorRT environment will load correctly.

### Export/training dependencies

Export uses the Python model package, PyTorch, torchvision through model/helpers, and the ONNX exporter dependencies compatible with that PyTorch version. Verification additionally imports NumPy and ONNX Runtime; FP16 verification requires a usable CUDA provider or is explicitly skipped by the script. Newer exporter paths may require `onnxscript`. There is no pinned environment lockfile here; record tested versions.

These Python tools are needed for producing/verifying models, not for every frame of C++ inference. Inspect `vision_py` import paths so the checkpoint and exported architecture actually match.

## 5. Inputs, outputs, and assumptions

| Direction | Default topic/type | Meaning |
|---|---|---|
| Input | `/zed_node/monocamera/image_raw`, Image | `bgr8`, `rgb8`, `bgra8`, or `rgba8`; other encodings rejected |
| Input | `/zed_node/monocamera/camera_info`, CameraInfo | First calibration K/size used to initialize IPM; subscription then removed |
| Input | `/imu`, Imu | Latest orientation-derived pitch; initial pitch zero |
| Output | `/pc_whitelane`, PointCloud2 | All cleaned white-mask pixels projected to ground, optionally subsampled |
| Output | `/pc_yellowlane`, PointCloud2 | All cleaned yellow-mask pixels projected to ground |
| Output | `/pc_stopline`, PointCloud2 | Nearest/lowest stop-mask pixel per sampled image column, projected |
| Output | `/detections`, DetectionArray | Box/class/confidence and OCR-adjusted class names |

The input image subscription is best-effort depth 1 to avoid stale queued frames. CameraInfo/IMU and cloud outputs use SensorDataQoS. Detection output is reliable depth 5. Inspect actual endpoint QoS before diagnosing missing data.

All output clouds use the original image acquisition timestamp and `ground_frame`, default `link_base`. Clouds have x/y/z float32 fields at byte offsets 0/4/8, 12-byte points, height 1, and z=0. Empty clouds are published when no valid ground pixels survive.

Detection headers also use that ground-frame header, while boxes are in **model-input pixel coordinates**, not ground coordinates or necessarily original camera pixels. This distinction must be reconciled with fusion's camera intrinsics. Changing input resolution without validating box scaling can break object depth while lane clouds appear plausible.

The camera may differ in resolution from the model: GPU preprocessing resizes, and the first CameraInfo intrinsics are scaled to model width/height for IPM. If camera resolution/calibration changes during the run, the node does not rebuild calibration automatically. Restart with consistent configuration.

The flat-ground projection assumes known camera height, pitch and small fixed forward offset, no general camera roll/yaw/extrinsic TF calibration, and relevant pixels on the road plane. It does not correct lens distortion here. IMU pitch is latest available, not synchronized to image acquisition, and no age/validity gate is applied.

## 6. Frame processing in detail

### Startup and engine validation

The node reads parameters, optionally enables CUDA spin-wait and memory locking, loads/builds the engine, allocates persistent GPU/pinned/message scratch buffers, initializes the OCR verifier, and creates callback groups/subscriptions.

Expected named tensors are:

| Name | Shape/role |
|---|---|
| `image` | `(1,3,H,W)` input |
| `lane_logits` | `(1,>=4,H,W)` segmentation |
| `cls_logits` | `(1,N,C)` detection class logits |
| `centerness` | `(1,N,1)` detection quality score |
| `boxes` | `(1,N,4)` box coordinates |

Only FP16/FP32 I/O is supported. The export intentionally keeps boxes FP32 to preserve subpixel precision at large coordinates. Segmentation class assumptions are background 0, white 1, yellow 2, stop line 3; changing `num_seg_classes` alone does not redesign the postprocessor. The current node declares that parameter but does not use it to configure arbitrary class-to-output mapping.

Engine loading validates names/shapes and deserializability. **There is no model-content or timestamp comparison against a changed ONNX file.** A valid existing engine can remain in use after changing weights. Use `rebuild_engine:=true` or a versioned engine path after model changes. A failed/unusable engine triggers rebuilding.

### GPU stage and CPU tail

The image callback rejects malformed layout/unsupported encoding and waits until calibration is initialized. It copies image bytes into staging, configures source stride/format, launches the GPU pipeline, and waits for results.

Preprocessing converts color/layout, resizes and normalizes by `(pixel/255 - mean)/std`. The graph runs inference, class-mask selection, morphology/component cleanup, detection-candidate filtering, and stop-line edge extraction. Cleaned masks are downloaded with image-sized capacity. CPU code sorts/suppresses candidates, enumerates retained white/yellow pixels, and performs IPM.

The design removes repeated small allocation/kernel overhead from the steady GPU pipeline, but does not mean literally no per-frame work/allocation occurs anywhere: ROS publication, resizing on source changes, OCR crops and worker operations still have costs. Image work has a separate mutually-exclusive callback group from auxiliary callbacks so IMU/CameraInfo can be serviced concurrently.

Detection candidates are capped at 2048 (`kMaxCand`); sampled stop-edge columns at 2048 (`kMaxCols`). Dense lane masks are not compacted into the old fixed skeleton buffer. Validate bounds before using unusually large image dimensions.

### Ground projection

For image row v, define `alpha = atan((v-cy)/fy)` and `theta = alpha + cam_pitch + bot_pitch`. Forward ground distance is `cam_height/tan(theta)`; points near/above the horizon or outside range are discarded. Lateral position comes from horizontal pixel displacement and the ray geometry. z is zero.

Per-row trigonometric terms are cached at initialization. Defaults `min_angle=0.01` rad and `cam_x=0.02` m live in `IpmParams`; they are not declared ROS parameters. Verify the physical mounting offset rather than merely relabeling a camera-ground estimate as robot-base geometry.

### Sign OCR

Generic sign boxes are associated across frames using IoU. Sufficiently tall full-camera-resolution crops are copied for a worker; the image callback does not wait for Tesseract. Crop preprocessing extracts/normalizes lettering and thresholds it. Tesseract reads a single uppercase text line, without ordinary dictionary correction.

Reads below confidence/length criteria are ignored. The target word is compared to known negative words using **edit distance**, the number of insertions/deletions/substitutions needed to match. Repeated target votes must meet `sign_confirm_votes` and outnumber negative votes. Other-word votes can mark a decoy; ambiguous tracks remain pending. Decided tracks are read less frequently; unseen tracks expire after a frame-count TTL.

Confirmed signs are published as `stop_sign`; pending/decoy signs as `unknown`. Their IDs default to model-class-count and count+1. Other detections are unchanged. These names/IDs can differ from the model's five-class vocabulary.

**Current integration gap:** `vision_node.cpp` changes class/ID but does not explicitly set `is_stop_sign` and `sign_real_prob` from the verdict. Downstream fusion/BT code uses those fields in its own rules. Validate the complete sign contract instead of assuming OCR class naming alone enables real-sign intersection stopping. See the [interface guide](../vision_interfaces/DOCUMENTATION.md).

## 7. Complete vision_node parameter reference

Most parameters are copied at construction. Restart after edits. `config/vision.yaml` is only a partial profile and is not automatically loaded by `ros2 run`.

| Parameter(s) | Default(s) | Purpose |
|---|---|---|
| `image_topic` | `/zed_node/monocamera/image_raw` | Image subscription |
| `cam_info_topic` | `/zed_node/monocamera/camera_info` | Calibration subscription |
| `imu_topic` | `/imu` | Pitch source |
| `pc_whitelane_topic`, `pc_yellowlane_topic`, `pc_stopline_topic` | `/pc_whitelane`, `/pc_yellowlane`, `/pc_stopline` | Cloud outputs |
| `detections_topic` | `/detections` | Detection output |
| `ground_frame` | `link_base` | Output frame label; must match actual projection geometry |
| `subsample_step` | 1 | Mask stride; at least 1 |
| `cam_pitch`, `cam_height` | 0.4 rad, 1.606 m | Camera-ground geometry |
| `max_range` | 8.0 m | IPM forward cutoff |
| `onnx_path` | `hydranet.onnx` | Model graph; YAML overrides with machine-specific absolute path |
| `engine_path` | empty | Derive `<onnx-stem>.fp16.engine` or `.fp32.engine` |
| `rebuild_engine` | false | Force recompilation from ONNX |
| `use_fp16` | true | Precision/build convention; strong typing follows ONNX dtype |
| `trt_workspace_mb` | 2048 | TensorRT build workspace budget |
| `trt_opt_level` | 3 | Builder optimization level |
| `input_height`, `input_width` | 544, 960 | Model dimensions |
| `num_seg_classes`, `num_obj_classes` | 4, 5 | Segmentation declaration; object-count consistency warning |
| `class_names` | barrel, tyre, pothole, sign, pedestrian | Must match engine label ordering; mismatch falls back to `cls0`, etc. |
| `score_thresh` | 0.35 | Candidate confidence threshold |
| `nms_iou` | 0.5 | Box-overlap suppression threshold |
| `max_detections` | 50 | Final detection count cap |
| `mean` | [0.485,0.456,0.406] | RGB normalization means |
| `std` | [0.229,0.224,0.225] | RGB normalization divisors |
| `open_k`, `close_k` | 3, 5 | Morphological kernel sizes |
| `min_area`, `min_perimeter` | 150, 50 | Mask-component cleanup thresholds in image units |
| `cuda_graph` | true | Capture/replay GPU pipeline |
| `spin_wait` | true | Busy-wait scheduling: latency/CPU tradeoff |
| `lock_memory` | true | Attempt mlockall; failure logs warning |
| `rt_priority` | 0 | Image-thread SCHED_FIFO priority; 0 disables |
| `profile_timing`, `profile_period` | true, 50 | Stage/latency reports every N frames |
| `use_sim_time` | ROS default false | Match simulation/fixture clock |

OCR parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `sign_ocr_enable` | true | Enable verifier; missing OCR data can fail startup |
| `sign_class_name` | `sign` | Model class whose boxes are verified |
| `sign_target_word` | `STOP` | Accepted text |
| `sign_negative_words` | [SOUP, IGVC] | Known decoys for ambiguity handling |
| `sign_tessdata_path` | empty | Tesseract data path; otherwise environment/system default |
| `sign_min_height_px` | 24 | Minimum crop height in original camera pixels |
| `sign_ocr_every_n` | 2 | Read cadence for pending tracks |
| `sign_confirm_votes`, `sign_reject_votes` | 2, 2 | Evidence counts for real/decoy |
| `sign_min_word_conf` | 40 | Tesseract confidence threshold, 0–100 |
| `sign_max_edit` | 1 | Permitted target/negative word edit distance |
| `sign_track_ttl` | 20 frames | Unseen-track lifetime; not seconds |
| `stop_sign_class_id`, `unknown_sign_class_id` | -1, -1 | Auto IDs when negative |
| `sign_verbose` | false | OCR read logs |
| `sign_debug_dir` | empty | Optional crop/preprocessed-image dump directory |

Internal verifier defaults include IoU association 0.2 and maximum 400 debug jobs; these are not ROS-exposed settings. The helper's default crop threshold is 20 but the ROS node passes 24, so use the node value when tuning runtime.

## 8. Build, export, and run

All commands start at the workspace root. Supply your actual trusted checkpoint and model paths; placeholder paths are not bundled artifacts.

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-up-to vision_cpp --cmake-args -DCMAKE_BUILD_TYPE=Release
# If TensorRT is outside standard search locations, add:
# -DTENSORRT_ROOT=/path/to/TensorRT
source install/setup.bash
```

The package installs `vision_node`, `hydranet_recorder_node`, `build_engine`, `export_onnx.py`, and config files. It does not automatically export a model, install your checkpoints, or build `vision_py` merely because the export script imports it.

In a Python environment with the model importable:

```bash
PYTHONPATH="$PWD/src/vision_py${PYTHONPATH:+:$PYTHONPATH}" \
  python3 src/vision_cpp/scripts/export_onnx.py \
  --weights /path/to/sim_finetuned.pt \
  --out /tmp/hydranet.onnx --variant base --h 544 --w 960 --verify

ros2 run vision_cpp build_engine /tmp/hydranet.onnx \
  --out /tmp/hydranet.fp16.engine --h 544 --w 960 --workspace-mb 2048
```

The export defaults to FP16 and needs a functioning GPU for that path. `--fp32` selects FP32 export. The script reports numerical differences for verification; it does not enforce a universal pass threshold. Check whether verification was skipped and establish tolerances for the model.

Run with explicit profile/path overrides:

```bash
ros2 run vision_cpp vision_node --ros-args \
  --params-file src/vision_cpp/config/vision.yaml \
  -p onnx_path:=/tmp/hydranet.onnx \
  -p engine_path:=/tmp/hydranet.fp16.engine \
  -p use_sim_time:=true
```

The YAML key is `vision`, matching the node. When using a camera exposing `/stereocamera/...`, override `image_topic` and `cam_info_topic` explicitly; those are not the current defaults. Start the sensor/CameraInfo/IMU publishers separately. Do not also run Python vision on identical outputs.

### Overlay recorder

`hydranet_recorder_node` runs its own inference, overlays masks/boxes, publishes `/hydranet/overlay` and writes video. It is a debugging tool, not a second source of production lane clouds. Running it concurrently can consume substantial additional GPU resources.

```bash
ros2 run vision_cpp hydranet_recorder_node --ros-args \
  -p onnx_path:=/tmp/hydranet.onnx \
  -p output_path:=/tmp/hydranet_output.mp4 -p use_sim_time:=true
```

Its parameters are `image_topic`, `output_topic` (empty disables image publication), `output_path`, `fps=30`, `fourcc=mp4v`, `onnx_path`, `engine_path`, `use_fp16=true`, `input_height=544`, `input_width=960`, `class_names=[]`, `score_thresh=0.35`, `nms_iou=0.5`, `max_dets=100`, `mask_alpha=0.45`, and the same normalization arrays. Note `max_dets`, not the main node's `max_detections`. It does not perform the main node's sign OCR classification.

## 9. Testing guide

The CMake file currently registers no CTest/ament test suite. The CPU comparison files are manual legacy helpers and do not validate GPU inference or OCR. The Python comparison expects a `./cpu_test` binary plus local scratch files. From the workspace root, this standalone workflow keeps scratch files outside the source tree:

```bash
vision_source_root="$PWD/src/vision_cpp"
vision_test_dir=$(mktemp -d /tmp/self_drive_vision_cpu.XXXXXX)
g++ -std=c++17 -O2 -I"$vision_source_root/include" \
  "$vision_source_root/test/cpu_test.cpp" \
  "$vision_source_root/src/ipm.cpp" \
  "$vision_source_root/src/thinning.cpp" \
  -o "$vision_test_dir/cpu_test"
cd "$vision_test_dir"
python3 "$vision_source_root/test/cpu_test.py"
```

This helper needs a compiler and NumPy, not a running ROS graph. It prints ordering equality and maximum IPM error; inspect those outputs, since the script does not assert a numerical tolerance for every reported comparison. Return to the workspace root before later workspace-relative commands.

During documentation validation, this command compiled and ran successfully: 686 pixels had identical ordering, both implementations produced 686 projected points, and maximum absolute coordinate difference was approximately `1.18e-7` m. This validates the synthetic CPU helper case only; GPU inference, OCR and vehicle behavior were not exercised.

Validate in this order:

1. **Environment:** driver, CUDA/TensorRT loading, model path, tensor names/dimensions/dtypes, English OCR data.
2. **Model parity:** compare Python and exported ONNX on fixed images; compare TensorRT detections/masks with documented tolerances.
3. **Geometry:** use known pixels/calibration/pitch and verify projected distances/lateral signs. Check changed camera resolution and actual mounting geometry.
4. **ROS contracts:** same image stamp on all three clouds, correct frames/QoS, empty outputs, malformed encoding behavior, box-coordinate domain.
5. **OCR:** STOP, SOUP, IGVC, unreadable/too-small crops, occlusion, track loss, multiple signs, vote cadence, and downstream authenticity fields.
6. **Mapping integration:** verify accumulating white/yellow maps and skeletons with moving TF, not just a visually plausible image overlay.
7. **Performance:** measure camera-stamp-to-done age, processing time, dropped frames, and CPU/GPU contention on the target hardware.

```bash
ros2 topic info /zed_node/monocamera/image_raw -v
ros2 topic echo /zed_node/monocamera/camera_info --once --qos-reliability best_effort
ros2 topic hz /pc_whitelane
ros2 topic echo /detections --once
ros2 param dump /vision
```

Profiling distinguishes copy, GPU time, wait, CPU tail, publication, total callback time and timestamp-to-completion latency. Wait time and GPU time overlap conceptually; do not sum every printed column as independent work. Clock mismatch can make latency meaningless.

For debugging OCR, use a writable debug directory and `sign_verbose=true`; inspect actual camera crops at the trigger distance. A red sign-shaped box is not enough evidence to distinguish words.

## 10. Troubleshooting and development

| Symptom | Investigation |
|---|---|
| Startup engine error | Libraries/GPU, tensor names/shapes, stale cached engine, precision/export compatibility |
| Starts but publishes nothing | First CameraInfo, topic names/QoS, supported encoding, image layout |
| Clouds mirrored or wrong distance | Intrinsics, model scaling, pitch sign, height, camera offset, flat-ground assumption |
| Boxes correct in overlay but fusion wrong | Model versus camera pixel coordinates and frame/CameraInfo contract |
| Sign remains unknown | Crop height/readability, English OCR data, vote thresholds/cadence, track lifetime |
| Stop class appears but BT does not stop | Authenticity fields, fusion rules, valid stop-line geometry, BT configuration |
| Changing weights has no effect | Rebuild/version cached engine explicitly |
| High latency despite high GPU throughput | Queueing, CPU OCR/cleanup/publication, recorder contention, clock mismatch |

For a new model, change export, tensor validation, class mapping, normalization and postprocessing together. For a new camera, validate full projection calibration before tuning map evidence. For optimizations, preserve timestamps/frames, finite output, candidate limits and downstream contracts. Record the model hash, engine build environment, parameters and fixture data with every evaluation.
