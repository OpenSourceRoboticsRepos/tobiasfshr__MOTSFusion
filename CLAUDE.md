# CLAUDE.md

## What this is

MOTSFusion (Luiten, Fischer, Leibe, "Track to Reconstruct and Reconstruct to Track", RA-L 2020 / ICRA 2020).
Multi-object tracking and segmentation (KITTI MOTS / KITTI tracking) in two stages:

1. **2D tracklets** (`tracker/segmentation_tracking.py`): per-frame detections + instance masks are linked with
   optical-flow-warped mask IoU (Hungarian assignment).
2. **3D reconstruction tracking** (`tracker/create_dynamic_transforms.py`, `tracker/reconstruction_tracking.py`):
   masks are lifted to 3D with stereo disparity and camera ego-motion (ORB-SLAM2), per-object dynamic
   transforms are estimated, tracklets whose 3D motion agrees are merged (gaps filled), and tracks are
   extrapolated; masks for filled/extrapolated boxes come from BB2SegNet (box-to-mask network).

Inputs are all precomputed by `precompute.py`: segmentations (BB2SegNet), optical flow + disparity
(lmb-freiburg netdef_models FlowNet3/DispNet3 CSS-ft-kitti, TensorFlow), ORB-SLAM2 poses, and 3D point images.
`main.py` runs the tracker and evaluates with the bundled copy of `mots_tools` (`eval/mots_eval`).

## Layout

- `main.py`, `precompute.py`, `config.py`, `configs/` (JSON with `#` comments)
- `tracker/`, `utils/`, `file_io/`, `visualization/`, `eval/` (mots_eval = mots_tools, mot_eval = KITTI devkit)
- `external/BB2SegNet/refinement_net` (PReMVOS refinement net code, TF 1; weights not in repo),
  `external/netdef_models` (network definitions only), `external/ORB_SLAM2` (modified copy, only `stereo_kitti`)

## Docker (replication files)

- `Dockerfile`: `nvcr.io/nvidia/tensorflow:23.03-tf1-py3` (TF 1.15.5, CUDA 12.1, Python 3.8) +
  lmbspecialops (eccv18, patched by `docker/patch_lmbspecialops.sh` for TF 1.15 / CUDA 12 / sm_86) + netdef_slim.
  Default command: `docker/netdef_selftest.py` (data-free GPU check of the custom ops and both graphs).
- `docker/Dockerfile.orbslam2`: Ubuntu 18.04 + Pangolin v0.5 + the bundled ORB-SLAM2 (`stereo_kitti`, headless,
  frame pacing fixed), vocabulary and `docker/KITTI.yaml` settings template added.
- `docker/fetch_data.sh <data> <weights>`: KITTI MOTS val sequences (range requests on the KITTI zips), calib,
  MOTS GT, released TrackR-CNN detections + BB2SegNet segmentations, netdef snapshots, and the BB2SegNet stand-in.
- `docker/run_pipeline.sh <data> <weights>`: netdef flow/disp (`docker/netdef_flow_disp.py`), ORB-SLAM2 poses
  (`docker/orbslam_poses.py`), point images (`precompute.py`), tracking + eval (`main.py`) with
  `docker/config_val_trackrcnn_bb2segnet` (paper Table I row "TrRCNN + BB2SegNet").
- `docker/run_tool.py`: runs `main.py` / `precompute.py` with a `scipy.misc.imread` shim (removed in scipy 1.2).

Build:

    docker build -t osrr/tobiasfshr__motsfusion:demo .
    docker build -t osrr/tobiasfshr__motsfusion:orbslam2 -f docker/Dockerfile.orbslam2 .
    docker run --rm --gpus all osrr/tobiasfshr__motsfusion:demo      # [demo] RESULT: PASS

## Data layout

`<data>` is mounted at `/opt/MOTSFusion/data` (the configs use `./data/...`); `<weights>` at `/weights`
(writable: netdef_slim creates log folders next to the snapshots).

    <data>/KITTI_tracking/train/images/<seq>/image_2/*.png, image_3/*.png, <seq>.txt (KITTI calib)
    <data>/mots_gt/<seq>.txt                          (KITTI MOTS instances_txt)
    <data>/out/detections_segmentations_trackrcnn/    (released, Google Drive)
    <data>/out/segmentations_trackrcnn_ourseg/        (released, Google Drive)
    <data>/out/flow_disp_netdef/, poses_orbslam/, point_imgs/, 2D_tracking_result/, 3D_tracking_result/  (generated)
    <weights>/netdef/{FlowNet3,DispNet3}/CSS-ft-kitti/training/00__kitti.train__S_custom/checkpoints/
    <weights>/bb2segnet/mapillary_quarter_jitter005_deeplab/mapillary_quarter_jitter005_deeplab-00000020.*

## Notes

- The original BB2SegNet checkpoint (Google Drive) is gone (404). The stand-in is the PReMVOS refinement net
  "general" checkpoint from PReMVOS_weights.zip (same code base and architecture, paper ref. [21]). It is only
  used for boxes created by the 3D stage (fill / extrapolation); the released segmentations of the detections
  were computed by the authors with the original BB2SegNet.
- Upstream `compute_disp_flow.py` rebuilds the TF graph and reloads the weights for every image pair;
  `docker/netdef_flow_disp.py` builds each graph once per sequence and writes only the files the tracker reads.
- precompute.py's `type=bool` flags are disabled with an empty string (`-compute_seg ""`).
- RAM: `main.py` holds a whole sequence of flow, occlusion and point images in memory (~10 GB for 0007).
