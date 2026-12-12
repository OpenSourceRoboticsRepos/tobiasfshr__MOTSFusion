#!/bin/sh
# Full MOTSFusion pipeline on the KITTI MOTS validation split (or the sequences given after <data>).
# <data> must follow the layout in CLAUDE.md ("Data layout"); <weights> holds the netdef
# snapshots and the BB2SegNet checkpoint (docker/fetch_data.sh writes both).
# Usage: docker/run_pipeline.sh <data> <weights> [seq ...]
set -e
DATA=$(realpath "$1")
WEIGHTS=$(realpath "$2")
shift 2
SEQS=${*:-0002 0006 0007 0008 0010 0013 0014 0016 0018}
IMG=osrr/tobiasfshr__motsfusion:demo
ORB=osrr/tobiasfshr__motsfusion:orbslam2
CFG=docker/config_val_trackrcnn_bb2segnet
RUN="docker run --rm -v $DATA:/opt/MOTSFusion/data"

echo "[pipeline] 1/4 DispNet3 disparity + FlowNet3 flow/occlusion (GPU)"
$RUN --gpus all --name osrr_motsf_netdef -v "$WEIGHTS":/weights $IMG \
    python docker/netdef_flow_disp.py data/KITTI_tracking/train/images data/out/flow_disp_netdef $SEQS
echo "[pipeline] 2/4 ORB-SLAM2 stereo camera poses (CPU)"
$RUN --name osrr_motsf_orb $ORB \
    python3 docker/orbslam_poses.py data/KITTI_tracking/train/images data/out/poses_orbslam $SEQS
echo "[pipeline] 3/4 point images (precompute.py, upstream code)"
$RUN --name osrr_motsf_points $IMG \
    python docker/run_tool.py precompute.py -config $CFG -compute_seg "" -compute_flow_and_disp "" -compute_poses ""
echo "[pipeline] 4/4 tracking + MOTS evaluation (main.py, upstream code)"
$RUN --gpus all --name osrr_motsf_main -v "$WEIGHTS":/weights $IMG \
    python docker/run_tool.py main.py -config $CFG
