# RGBD ObjectPose

[简体中文](README.zh-CN.md) · [Measured results](docs/results.md)

Offline 6D pose estimation for four known CAD objects on BOP LM-O. The command-line pipeline takes an aligned RGB image, a 16-bit depth image and per-frame calibration. It returns the rigid model-to-camera transform, a projected 3D box and a transformed CAD point cloud. Use a supplied instance mask to run the geometry pipeline, or use the adapted YOLO26 front end.

The current automatic route uses two scales of FastSAM proposals, a DINOv2 bank of independent LINEMOD reference images, and reverse visible-surface ICP after multi-view CAD registration. It accepts RGB-D and camera data directly and outputs poses with a configurable visible-depth support gate. [Full evaluation](docs/results.md#occlusion-and-coverage-evaluation)

```mermaid
flowchart LR
    RGB["RGB image"] --> MASK["FastSAM + DINOv2 mask"]
    MASK --> POINTS["Masked depth backprojection"]
    DEPTH["Depth + calibration"] --> POINTS
    POINTS --> RANSAC["Multi-view CAD initialization"]
    CAD["Known CAD mesh"] --> RANSAC
    RANSAC --> ICP["Partial-surface ICP"]
    ICP --> SCORE["Visible-depth ranking"]
    SCORE --> OUTPUT["4×4 pose + projected box + PLY"]
```

Python coordinates training, ONNX inference and Open3D registration. The optional C++17 library implements the pinhole backprojection and depth-consistency scoring used during pose estimation. The NumPy path is also runnable.

## Install and build

Use Python 3.11 or 3.12 and a C++17 compiler. The training command uses a CUDA-capable PyTorch installation. Inference can use ONNX Runtime on CPU.

```powershell
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -e ".[dev,segmentation]"
cmake -S . -B build
cmake --build build --config Release
python -m pytest -q
```

Ensure that the PyTorch installed for training has CUDA support. With the Visual Studio generator, use `build/Release/objectpose_geometry.dll` below. With Ninja on Windows, use `build/objectpose_geometry.dll`. On Linux, activate via `source .venv/bin/activate` and use `build/libobjectpose_geometry.so`. Omit `--native-library` to select NumPy.

## Data and coordinates

- Obtain `lmo_base.zip`, `lmo_models.zip`, `lmo_test_bop19.zip` and `lmo_train.zip` from the official LM-O repository. Extract the first three so that `data/lmo/` contains `models/`, `models_eval/` and `test/000002/`. Keep `test_targets_bop19.json` under `data/lmo/` or `data/lmo/lmo/`.
- Keep the synthetic training archive at `data/archives/lmo_train.zip`. Download Ultralytics' `yolo26n-seg.pt` to `data/archives/yolo26n-seg.pt`. The converter uses the isolated renders for ape, can, driller and eggbox. It composes procedural backgrounds and reserves a contiguous view-index block for synthetic validation. The real LM-O test images are separate.
- The pinhole matrix `cam_K` and `depth_scale` come from the dataset's `scene_camera.json`. Scale raw depth into millimeters before backprojection. The transform maps CAD coordinates into the camera frame, `p_camera = R p_model + t`, with `t` in millimeters. Inputs supplied to the CLI must already share a pixel grid.

[BOP LM-O data](https://huggingface.co/datasets/bop-benchmark/lmo) · [BOP data format](https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets_format.md) · [YOLO26](https://docs.ultralytics.com/models/yolo26/) · [Open3D registration](https://www.open3d.org/docs/latest/tutorial/pipelines/global_registration.html)

## Train

```powershell
python -m objectpose.training data/archives/lmo_train.zip data/yolo-lmo
python -m objectpose.train_seg data/yolo-lmo/dataset.yaml --epochs 20
```

The command trains the segmenter and exports the selected checkpoint as static 416×416 ONNX. Ultralytics uses an incremented run directory if `artifacts/segment` already exists. Use the output checkpoint path in subsequent commands.

## Run reference matching with multi-view registration

Install the reference frontend with `python -m pip install -e ".[reference]"`. Download the following public checkpoints into `data/archives/`.

| Local file | Source |
| --- | --- |
| `FastSAM-s.pt` | [Ultralytics release asset](https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-s.pt) |
| `dinov2-vits14.safetensors` | [DINOv2 small model weights](https://huggingface.co/facebook/dinov2-small/blob/main/model.safetensors) |
| `dinov2-vits14-config.json` | [DINOv2 small configuration](https://huggingface.co/facebook/dinov2-small/blob/main/config.json) |

Extract the RGB images, visible masks, and scene JSON files from LM BOP19 scenes 1, 5, 8 and 10 into `data/lm-independent/test`, using the source below. These sequences are separate from LM-O scene 2. Build the descriptor bank with the command below.

```powershell
python -m objectpose.reference_masks data/lm-independent configs/lm_adaptation_split.json artifacts/lm-reference-bank-verified.npz --device 0
$scene = "data/lmo/test/000002"
$native = "build/Release/objectpose_geometry.dll"
$frame = 1103
$number = "{0:D6}" -f $frame
python -m objectpose.infer --rgb "$scene/rgb/$number.png" --depth "$scene/depth/$number.png" --camera "$scene/scene_camera.json" --image-id $frame --models data/lmo/models --reference-bank artifacts/lm-reference-bank-verified.npz --registration views-occlusion --multiscale --confidence 0.65 --min-depth-support 0.25 --device 0 --native-library "$native" --output artifacts/reference-demo
```

`--device cpu` runs the same frontend on a CPU. The reference route selects at most one instance per configured category. It reads RGB, aligned depth, calibration, the bank, and CAD models. The bank records its DINOv2 and data fingerprints and rejects a mismatching encoder. The occlusion-oriented registrar checks 720 CAD orientations, carries forward up to 12 hypotheses, and adds an observation-to-CAD refinement against projected visible model samples. The original 252-view registrar is available with `--registration views`; omitting `--multiscale` uses the 1024-only mask frontend. The previous YOLO26/FPFH and supplied-mask routes remain reproducible below.

```powershell
python -m objectpose.benchmark data/lmo artifacts/views-occlusion-multiscale-live.json --per-object 0 --registration views-occlusion --multiscale --reference-bank artifacts/lm-reference-bank-verified.npz --device 0 --confidence 0.65 --min-depth-support 0.25 --native-library "$native"
```

[CNOS method reference](https://nv-nguyen.github.io/cnos/) · [LM BOP data](https://huggingface.co/datasets/bop-benchmark/lm/tree/main) · [DINOv2](https://huggingface.co/facebook/dinov2-small)

## Compare public BOP results and enable optional fallback

Download the pose CSVs from the public submission pages linked in [the comparison report](docs/results.md#same-target-comparison-with-public-bop-submissions). The comparator measures the exact project target subset, using the official annotations after inference.

```powershell
python -m objectpose.compare_bop data/lmo artifacts/bop-same-metric-comparison.json --source ObjectPose artifacts/views-occlusion-multiscale-live.json --source GPose2023 data/archives/gpose2023-lmo-public.csv
```

Add `--fallback-weights artifacts/segment-adapted-verified/weights/best.onnx` to the reference-bank inference command to recover some missing class poses with the adapted YOLO branch. The fallback uses CPU ONNX, a confidence floor of 0.005, and a visible-depth gate of 0.40 by default. It preserves every accepted primary pose.

## Reproduce the YOLO26 adaptation

Obtain [the LM BOP19 archive](https://huggingface.co/datasets/bop-benchmark/lm/tree/main) and extract the RGB images, visible masks, and scene JSON files for scenes 1, 5, 8, and 10 under `data/lm-independent/test`. The committed selection manifest lists the exact frame and mask index for each split. The LM-O test sequence comes from LM scene 2, which is excluded from training and validation. See the report for pixel-hash overlap checks.

```powershell
python -m objectpose.mixed_training data/lm-independent data/yolo-lm-adapted-verified --selection configs/lm_adaptation_split.json
python -m objectpose.train_seg data/yolo-lm-adapted-verified/dataset.yaml --epochs 10 --name segment-adapted-verified --weights artifacts/segment-adapted/weights/best.pt
```

The second command starts from the intermediate LM checkpoint if you have already trained it. To train directly from the Ultralytics initialization, leave out `--weights` and budget a full training run. The converter uses 520 original training frames plus 520 composites and 140 original validation frames. It subtracts the pasted foreground from occluded instances and retries a composite if the rasterized YOLO polygon has IoU under 0.90 with the target mask.

## Run one real frame with a supplied mask

The example uses the official visible mask for object 5 as an external input. It provides camera parameters and depth but no pose annotation to the CLI. This selected example returned a 2.67 mm MSSD when compared with the reference afterwards.

```powershell
$scene = "data/lmo/test/000002"
$native = "build/Release/objectpose_geometry.dll"
python -m objectpose.infer --rgb "$scene/rgb/001103.png" --depth "$scene/depth/001103.png" --camera "$scene/scene_camera.json" --image-id 1103 --models data/lmo/models --mask "$scene/mask_visib/001103_000001.png" --object-id 5 --native-library "$native" --output artifacts/mask-assisted-demo
```

Use a fresh output directory when reproducing a previous run.

## Run the adapted automatic front end

```powershell
$scene = "data/lmo/test/000002"
$native = "build/Release/objectpose_geometry.dll"
python -m objectpose.infer --rgb "$scene/rgb/001103.png" --depth "$scene/depth/001103.png" --camera "$scene/scene_camera.json" --image-id 1103 --models data/lmo/models --weights artifacts/segment-adapted-verified/weights/best.onnx --native-library "$native" --output artifacts/demo
```

The CLI reads calibration and images. Both modes write `poses.json` and `overlay.png`. A detection whose pose passes the visible-depth support check also receives an object-instance PLY. A rejected registration has a failure reason in the JSON.

## Evaluate

```powershell
python -m objectpose.benchmark data/lmo artifacts/geometry-full.json --per-object 0 --native-library "$native"
python -m objectpose.benchmark data/lmo artifacts/automatic-full.json --per-object 0 --native-library "$native" --segmenter artifacts/segment-adapted-verified/weights/best.pt --device 0
```

Both runs use the same 754 target instances in the official BOP19 manifest for the four selected classes. The geometry run supplies the visible mask. The automatic run selects the highest-confidence predicted mask of the target class and uses the reference mask only to compute mask IoU. It counts misses in the denominator. This measures target-level pose success and mask recall at a fixed threshold. See [measured results](docs/results.md) for the metric, failure analysis and the equal-budget ICP comparison.
