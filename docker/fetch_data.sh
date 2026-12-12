#!/bin/sh
# Download everything the MOTSFusion validation run needs (~6.5 GB) into <data> and <weights>.
#   <data>/KITTI_tracking/train/images/<seq>/{image_2,image_3,<seq>.txt}  KITTI tracking (val seqs)
#   <data>/mots_gt/<seq>.txt                                              KITTI MOTS instances_txt
#   <data>/out/detections_segmentations_trackrcnn/, segmentations_trackrcnn_ourseg/  released detections
#   <weights>/netdef/{FlowNet3,DispNet3}/CSS-ft-kitti/training/...        netdef_models snapshots
#   <weights>/bb2segnet/mapillary_quarter_jitter005_deeplab/              BB2SegNet stand-in (PReMVOS)
# Usage: docker/fetch_data.sh <data> <weights>
set -e
HERE=$(dirname "$(realpath "$0")")
mkdir -p "$1" "$2"
DATA=$(realpath "$1"); WEIGHTS=$(realpath "$2")
TMP=$(mktemp -d)
mkdir -p "$DATA/KITTI_tracking/train/images" "$DATA/mots_gt" "$DATA/out"

python3 "$HERE/fetch_kitti_val.py" "$DATA/KITTI_tracking/train/images"
curl -sfL -o "$TMP/calib.zip" https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_calib.zip
unzip -q "$TMP/calib.zip" -d "$TMP/calib"
for s in 0002 0006 0007 0008 0010 0013 0014 0016 0018; do
  cp "$TMP/calib/training/calib/$s.txt" "$DATA/KITTI_tracking/train/images/$s/$s.txt"
done
curl -sfL -o "$TMP/gt.zip" https://www.vision.rwth-aachen.de/media/resource_files/instances_txt.zip
unzip -q "$TMP/gt.zip" -d "$TMP/gt" && cp "$TMP"/gt/instances_txt/*.txt "$DATA/mots_gt/"
# train/val TrackR-CNN detections + BB2SegNet segmentations (README link, Google Drive, 74 MB)
curl -sfL -o "$TMP/trackrcnn.zip" "https://drive.usercontent.google.com/download?id=1Rb63G4j6lap2Zk4zKOlYX_YJozAdduPD&export=download&confirm=t"
unzip -q -o "$TMP/trackrcnn.zip" -d "$DATA/out"

B=https://lmb.informatik.uni-freiburg.de/resources/binaries/net_models
for net in Flownet3:FlowNet3 DispNet3:DispNet3; do
  u=${net%%:*}; d=${net##*:}
  sub=CSS-ft-kitti/training/00__kitti.train__S_custom/checkpoints
  mkdir -p "$WEIGHTS/netdef/$d/$sub"
  for ext in data-00000-of-00001 index; do
    curl -sfL -o "$WEIGHTS/netdef/$d/$sub/snapshot-200000.$ext" "$B/$u/$sub/snapshot-200000.$ext"
  done
  # the ~400 MB .meta graph files are not needed (docker/netdef_flow_disp.py rebuilds the graph)
done
# PReMVOS refinement net (general weights) = BB2SegNet architecture; only its byte range of the 3.4 GB zip
curl -sf -r 1047844550-1505259367 -o "$TMP/premvos_refine.bin" https://www.vision.rwth-aachen.de/media/resource_files/PReMVOS_weights.zip
python3 "$HERE/extract_bb2segnet.py" "$TMP/premvos_refine.bin" "$WEIGHTS/bb2segnet"
rm -rf "$TMP"
echo "[fetch] done"
