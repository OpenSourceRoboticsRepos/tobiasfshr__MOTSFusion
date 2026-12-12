"""Run upstream compute_poses_orb (precompute.py step 3) for the given KITTI sequences.

Usage: python3 docker/orbslam_poses.py <images_dir> <out_dir> <seq> [<seq> ...]
images_dir contains <seq>/image_2, <seq>/image_3 and <seq>/<seq>.txt (KITTI calibration).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from external.ORB_SLAM2.compute_poses import compute_poses_orb  # noqa: E402
from utils.calibration_params import CalibrationParameters  # noqa: E402

ORB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external', 'ORB_SLAM2')


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return
    images, out, seqs = sys.argv[1], sys.argv[2], sys.argv[3:]
    for seq in seqs:
        seq_dir = os.path.join(images, seq) + '/'
        save = os.path.join(out, seq) + '/'
        if os.path.exists(save + 'CameraTrajectory.txt'):
            print(seq, 'already done', flush=True)
            continue
        calib = CalibrationParameters(seq_dir + seq + '.txt')
        compute_poses_orb(seq, calib, save, seq_dir, ORB + '/Examples/Stereo/', ORB + '/Vocabulary/ORBvoc.txt')
        n = sum(1 for _ in open(save + 'CameraTrajectory.txt'))
        print(seq, 'poses:', n, flush=True)


if __name__ == '__main__':
    main()
