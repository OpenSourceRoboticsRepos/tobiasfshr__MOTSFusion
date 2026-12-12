---
venue: RAL
year: 2020
repo: tobiasfshr__MOTSFusion
url: https://github.com/tobiasfshr/MOTSFusion
commit: 6e34eb7
paper: "Track to Reconstruct and Reconstruct to Track"
languages: Python, C++
ros: none
upstream_docker: none
replication_files: "CLAUDE.md, Dockerfile, .dockerignore, docker/Dockerfile.orbslam2, docker/patch_lmbspecialops.sh, docker/netdef_flow_disp.py, docker/netdef_selftest.py, docker/orbslam_poses.py, docker/KITTI.yaml, docker/run_tool.py, docker/config_val_trackrcnn_bb2segnet, docker/fetch_data.sh, docker/fetch_kitti_val.py, docker/extract_bb2segnet.py, docker/run_pipeline.sh"
base_image: "nvcr.io/nvidia/tensorflow:23.03-tf1-py3 (TF 1.15.5, CUDA 12.1); ubuntu:18.04 for ORB-SLAM2"
gpu_required: "yes (FlowNet3/DispNet3 and BB2SegNet inference; tracker and ORB-SLAM2 on CPU)"
data: "downloaded: KITTI tracking val sequences image_2+image_3 (4.6 GB via HTTP ranges), calib, KITTI MOTS instances_txt (4 MB), released TrackR-CNN detections + BB2SegNet segmentations (74 MB, Google Drive), netdef CSS-ft-kitti snapshots (0.9 GB), PReMVOS refinement-net weights (0.46 GB byte range)"
demo: "full pipeline on the 9-sequence KITTI MOTS validation split (2,981 frames): DispNet3 disparity + FlowNet3 flow/occlusion, ORB-SLAM2 stereo poses, point images, 2D + 3D tracking (main.py), evaluated with the bundled and the official mots_tools"
run_command: "docker build -t osrr/tobiasfshr__motsfusion:demo . && docker build -t osrr/tobiasfshr__motsfusion:orbslam2 -f docker/Dockerfile.orbslam2 . && docker/fetch_data.sh <data> <weights> && docker/run_pipeline.sh <data> <weights>"
result: partial
result_detail: "full pipeline on KITTI MOTS val (TrackR-CNN dets + released BB2SegNet segs): with car score threshold 0.75 (not in the released configs) 3D tracking gives cars sMOTSA 82.6 / MOTSA 90.3 / IDS 52 and pedestrians 59.6 / 72.8 / 36 vs paper 82.8 / 90.5 / 51 and 59.4 / 72.6 / 35, and the 2D stage matches the paper exactly (cars 81.9 / 89.6 / 102 / FP 41 / FN 695); released config (threshold 0.0): cars 81.7 / 90.3 / 103; partial because the original BB2SegNet checkpoint is gone (404) and the PReMVOS refinement net stands in for the 3D fill/extrapolation masks"
fixes: "lmbspecialops eccv18 ported to TF 1.15/CUDA 12/sm_86 (cudaPointerAttributes, absl StartsWith, C++14, drop LeakyRelu that clashes with TF's built-in op); netdef graphs built once per sequence instead of per frame pair, only tracker-read outputs written, snapshot found without the 400 MB .meta; ORB-SLAM2: stale tracked CMake caches removed, missing example targets dropped, headless viewer, quadratic frame-pacing sleep fixed, vocabulary and KITTI.yaml template added; scikit-image 0.18 (skimage.draw.circle), opencv/imbalanced-learn/vtk added; shims in docker/run_tool.py: scipy.misc.imread, Config.string alias, sklearn.decomposition.pca alias, NaN instead of SVD error for empty point sets, PCA skipped for objects with <2 3D points; USER env for refinement_net; KITTI val images fetched with HTTP range requests"
image_size: "16.9 GB (TF1 image, 16.3 GB of it the NGC base) + 1.4 GB (ORB-SLAM2)"
build_minutes: 15
work_minutes: 150
date: "2026-12-12"
---

## Summary

Rerun on the training/GPU machine. The earlier run (2026-12-07) logged this repository as `skipped_nn`
because every input of the tracker is a neural-network output; here those networks were run (inference
only, no training needed).

The whole MOTSFusion pipeline runs on the KITTI MOTS validation split (9 sequences, 2,981 frames):
FlowNet3/DispNet3 (lmb-freiburg netdef_models, TensorFlow 1) for optical flow, occlusion and disparity,
ORB-SLAM2 for stereo camera poses, `precompute.py` for the 3D point images, and `main.py` for 2D tracklets,
3D reconstruction-based merging/extrapolation and MOTS evaluation. The results were checked with the
official `mots_tools` as well as the bundled copy (identical numbers).

The paper's Table I rows "Ours (2D)" and "Ours" with TrRCNN detections + BB2SegNet segmentations are
reproduced. With the released configuration the pedestrian rows match (2D identical to the paper down to
FP and FN; 3D sMOTSA 59.5 vs 59.4, IDS 36 vs 35), but cars come out 1.1 sMOTSA lower with twice the ID
switches (81.7 / 90.3 / 103 vs 82.8 / 90.5 / 51). The car gap already exists in the 2D stage and comes from
the car detection score threshold: both released configs use 0.0 (fitting the RRC detections). A sweep of
that one parameter on the 2D stage showed 0.75 reproduces the paper's 2D car row exactly
(81.9 / 89.6 / IDS 102 / FP 41 / FN 695). With it the full 3D run gives cars 82.6 / 90.3 / IDS 52 and
pedestrians 59.6 / 72.8 / 36, against the paper's 82.8 / 90.5 / 51 and 59.4 / 72.6 / 35. The paper's
central claim holds: reconstruction-based merging halves the car ID switches (102 to 52; paper 102 to 51),
cuts pedestrian ID switches by a third (55 to 36; paper 55 to 35), and raises sMOTSA (+0.7 cars, +1.4
pedestrians; paper +0.9 / +1.2).

Classified `partial` (not `success`) because the original BB2SegNet checkpoint (Google Drive) is no longer available (404).
The PReMVOS refinement network (same code base and architecture, the paper's ref. [21]) stands in for it; it
is only used to segment boxes created by the 3D stage (fill and extrapolation). The segmentations of the
detections themselves are the authors' released BB2SegNet masks. Agreement of the stand-in with those masks
on the same boxes: mean IoU 0.81 (cars) / 0.76 (pedestrians).

## Repository

HEAD 6e34eb7 (2023-08-22, upstream unchanged). Python (tracker, eval, TF1 refinement_net code under
`external/BB2SegNet`), C++ (a modified ORB-SLAM2 copy with only the `stereo_kitti` example, including stale
CMake build folders from the authors' machine). `external/netdef_models` has only the network definitions;
weights, the lmbspecialops custom ops and netdef_slim are separate repositories. The README links the
BB2SegNet checkpoint (dead) and the train/val detections: RRC (4.4 MB, detections only) and TrackR-CNN
(74 MB, `detections_segmentations_trackrcnn_BB2SegNet.zip`, which also contains
`segmentations_trackrcnn_ourseg/`, the BB2SegNet masks for the TrackR-CNN boxes on the validation sequences).

## Steps

1. **Availability check.** KITTI tracking zips (`s3.eu-central-1.amazonaws.com/avg-kitti`, no form needed),
   calib, KITTI MOTS `instances_txt.zip`, Google Drive TrackR-CNN and RRC detections, and netdef snapshots
   (`lmb.informatik.uni-freiburg.de/resources/binaries/net_models/...`, 200 OK) are all reachable without a
   login. The BB2SegNet checkpoint (`1Jj3VpAo7WJ-8Tvr7M3XLTA2WrUivvvNA`) returns 404. `PReMVOS_weights.zip`
   (3.4 GB) is still online; its zip index shows `refinement_net/general_weights/*`, so only that byte range
   (0.46 GB) was downloaded and unpacked (`docker/extract_bb2segnet.py`) under the checkpoint name that
   `refinement_net/configs/live` loads. The TF saver restored it without missing variables.
2. **KITTI images.** The full image zips are 15.8 + 15.1 GB and the link ran at ~2-4 MB/s. The zips store
   PNGs uncompressed, so each sequence is one contiguous byte range: `docker/fetch_kitti_val.py` reads the zip
   index remotely and fetches only the 9 validation sequences (4.6 GB for both cameras) with parallel HTTP
   ranges.
3. **TF1 image.** TF 1.13/CUDA 9 has no Ampere kernels, so the base is NVIDIA's maintained TF 1.15.5 build
   (`nvcr.io/nvidia/tensorflow:23.03-tf1-py3`). lmbspecialops (eccv18 branch) needed porting
   (`docker/patch_lmbspecialops.sh`): `cudaPointerAttributes has no member "memoryType"` (CUDA >= 11),
   `StringPiece has no member starts_with` (absl), C++14, gencode for sm_86 only, linking
   `libtensorflow_framework.so.1` explicitly (`undefined symbol: _ZTIN10tensorflow8OpKernelE` otherwise),
   and the custom `LeakyRelu` op, which TF >= 1.8 already has: first `no attribute 'leaky_relu'`, then
   `Multiple OpKernel registrations match NodeDef ... LeakyRelu`. The custom kernels were dropped and
   `leaky_relu` mapped to `tf.nn.leaky_relu(alpha=0.1)` (lmbspecialops' default leak). The data-free
   self-test then builds and runs both networks on the GPU (`[demo] RESULT: PASS`).
4. **netdef inference.** Upstream `compute_disp_flow.py` rebuilds the TF graph and reloads ~470 MB of weights
   three times per frame. `docker/netdef_flow_disp.py` runs the same networks, inputs and file names but
   builds each graph once per sequence (0.06 s per pair after cuDNN autotuning), and writes only what the
   tracker reads (`disp.L`, `flow[0].fwd`, `occ[0].fwd`; the backward pass and mb/soft outputs would add
   ~20 MB per frame, ~60 GB in total). netdef_slim's evolution manager is global (cleared per network) and
   only lists a snapshot whose `.meta` exists (400 MB, never read), so the snapshot is located via its
   `.index`. Checks: the flow warp error on 0002 drops from 39.0 (zero flow) to 14.1 grey levels, and
   DispNet3 depth is ~6 m at the bottom image row and ~50 m near the horizon.
5. **ORB-SLAM2 image** (Ubuntu 18.04, OpenCV 3.2, Pangolin v0.5). Fixes: tracked `build/CMakeCache.txt`
   from `/home/fischer_t/...` (removed), `add_executable` for examples whose sources are not in the repo
   (dropped), viewer off. The bundled `stereo_kitti.cc` sleeps `0.1034 * frame_index` s per frame
   (`T = 0.1034 + tframe`), i.e. ~9 h for sequence 0007; changed to one frame period as in upstream
   ORB-SLAM2. `KITTI.yaml` (template with `$fx$` etc. that `compute_poses.py` fills) and `ORBvoc.txt` are
   not in the repo: the template was made from ORB-SLAM2's `KITTI04-12.yaml`. All 9 sequences tracked
   without loss (trajectory length = frame count).
6. **Point images and tracker** (`docker/run_tool.py` runs the upstream scripts with shims): missing
   `cv2`, `imblearn`, `vtk`; `skimage.draw.circle` (scikit-image pinned to 0.18.3); `scipy.misc.imread`;
   `os.environ["USER"]`; `precompute.py` calls `config.string()` which `Config` does not define (aliased to
   `str`); `sklearn.decomposition.pca` (now `_pca`). Two runtime crashes in the 3D stage when an object mask
   has no or one valid 3D point: `LinAlgError: SVD did not converge` in `compute_uncertainty` (a NaN matrix;
   MKL-backed numpy returns NaN there, so the shim does the same) and
   `Found array with 0 sample(s) ... PCA` / `n_components=2 must be between 0 and ... 1` in
   `get_center_point` (raises in any scikit-learn version; the shim uses the median position and skips the
   PCA heading, and such tracks are not extrapolated).
7. **Configuration.** `docker/config_val_trackrcnn_bb2segnet` = `configs/config_default` with TrackR-CNN
   detections and the released BB2SegNet segmentations (the paper's TrRCNN + BB2SegNet row); all tracker
   parameters unchanged. Note that `configs/config_default` lacks the `flow_disp_savedir` key that
   `precompute.py` reads.
8. **Car threshold sweep** (2D stage only, `detection_confidence_threshold_car`, official metric
   definitions): 0.0: 81.4 / 89.9 / IDS 162 / FP 259 / FN 388; 0.5: 82.7 / 90.7 / 102 / 72 / 573;
   0.7: 82.2 / 89.9 / 101 / 50 / 657; 0.8: 81.7 / 89.2 / 94 / 36 / 736; 0.9: 80.5 / 87.7 / 97 / 26 / 861.
   Paper 2D cars: 81.9 / 89.6 / 102 / 41 / 695, between 0.7 and 0.8.
9. **Full run with car threshold 0.75** (`docker/config_val_trackrcnn_bb2segnet` with
   `"detection_confidence_threshold_car": 0.75`, everything else unchanged): see Result.

## Result

`main.py` output (bundled eval; the "(*)" line uses the MOTS ID-switch definition the paper uses for
segmentation tracking; columns: sMOTSA car, ped, MOTSA car, ped, MOTSP car, ped, IDS car, ped):

```
2D tracking:
Results for table (*)
81.4	58.2	89.9	71.2	91.0	82.8	162	55
3D tracking:
Results for table (*)
81.7	59.5	90.3	72.8	91.0	82.7	103	36
time_2d 61.9   time_dyn 504.1   time_merge 25.2   time_exp 8.1   (s, 9 sequences)
```

Official `mots_tools` (f5689df) on the same results:

```
3D  Cars        sMOTSA 81.7  MOTSA 90.3  MOTSP 91.0  TP 7647  FP 295  FN 382  IDS 103
3D  Pedestrians sMOTSA 59.5  MOTSA 72.8  MOTSP 82.7  TP 2568  FP  97  FN 779  IDS  36
2D  Cars        sMOTSA 81.4  MOTSA 89.9  MOTSP 91.0  TP 7641  FP 259  FN 388  IDS 162
2D  Pedestrians sMOTSA 58.2  MOTSA 71.2  MOTSP 82.8  TP 2533  FP  94  FN 814  IDS  55
```

| KITTI MOTS val, TrRCNN + BB2SegNet | cars sMOTSA | MOTSA | IDS | peds sMOTSA | MOTSA | IDS |
|---|---|---|---|---|---|---|
| paper, Ours (2D) | 81.9 | 89.6 | 102 | 58.2 | 71.2 | 55 |
| this run, 2D | 81.4 | 89.9 | 162 | 58.2 | 71.2 | 55 |
| paper, Ours (3D) | 82.8 | 90.5 | 51 | 59.4 | 72.6 | 35 |
| this run, 3D | 81.7 | 90.3 | 103 | 59.5 | 72.8 | 36 |
| this run, 2D, car threshold 0.75 | 81.9 | 89.6 | 102 | 58.2 | 71.2 | 55 |
| this run, 3D, car threshold 0.75 | 82.6 | 90.3 | 52 | 59.6 | 72.8 | 36 |

FP / FN with car threshold 0.75 (bundled eval, same code as mots_tools): 2D cars 41 / 695 (paper 41 / 695),
3D cars 53 / 675 (paper 51 / 661), 3D pedestrians 96 / 777 (paper 99 / 784). Timing for the 9 sequences:
2D 38 s, dynamic transforms 439 s, merging 15 s, extrapolation 7 s (paper: 0.44 s per frame in total;
here ~0.17 s per frame).

Data-free check of the TF1 image: `docker run --rm --gpus all osrr/tobiasfshr__motsfusion:demo` prints the
DispNet3/FlowNet3 output shapes and `[demo] RESULT: PASS`.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/tobiasfshr__MOTSFusion.git
cd tobiasfshr__MOTSFusion
docker build -t osrr/tobiasfshr__motsfusion:demo .
docker build -t osrr/tobiasfshr__motsfusion:orbslam2 -f docker/Dockerfile.orbslam2 .
docker run --rm --gpus all osrr/tobiasfshr__motsfusion:demo          # self-test, [demo] RESULT: PASS
docker/fetch_data.sh <data> <weights>                                 # ~6.5 GB download
docker/run_pipeline.sh <data> <weights>                               # ~1 h on an RTX 3080 Laptop
```

For the paper's car threshold, set `"detection_confidence_threshold_car": 0.75` in a copy of
`docker/config_val_trackrcnn_bb2segnet` placed under `<data>` and run step 4 of `run_pipeline.sh` with
`-config data/<copy>`.

`run_pipeline.sh` runs netdef (GPU), ORB-SLAM2 (CPU), `precompute.py` (point images) and `main.py`, which
prints the evaluation. Disk: ~40 GB of intermediate files (flow/disp 21 GB, point images 16 GB). RAM: ~10 GB
for the longest sequence. For the official evaluation, copy `<data>/out/3D_tracking_result/<seq>/mots_result`
to `<dir>/<seq>.txt` and run `mots_tools/mots_eval/eval.py <dir> <data>/mots_gt mots_eval/val.seqmap`.

## Limitations / notes

- Earlier run (2026-12-07): `skipped_nn` (NN inference for segmentation, flow and disparity); this rerun ran
  the networks on the GPU machine.
- BB2SegNet stand-in (PReMVOS general refinement weights): affects only masks of boxes added by the 3D
  fill/extrapolation. Original checkpoint unavailable.
- The released configs do not contain the car score threshold used for the paper's TrackR-CNN rows (0.0 in
  both); 0.75 was found by sweeping the 2D stage against the paper's 2D car row (an exact match), so the 2D
  car agreement is fitted, while the 3D numbers obtained with it are an independent check.
- Not identical to the paper's environment: TF 1.15.5 instead of 1.13, lmbspecialops LeakyRelu replaced by
  TF's built-in op (same function), ORB-SLAM2 is non-deterministic, `sparsify()` subsamples 3D points with
  an unseeded RNG, and the run_tool shims change crash cases into "no estimate" (see Steps 6).
- RRC rows (Table I, cars only, 85.7 sMOTSA) not run: they need BB2SegNet segmentations of the RRC boxes,
  i.e. the missing checkpoint (the stand-in would make that row a stand-in result).
- KITTI MOTS test-set numbers need the benchmark server; not attempted.
