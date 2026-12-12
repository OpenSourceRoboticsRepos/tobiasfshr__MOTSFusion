"""Run an upstream entry point (main.py / precompute.py) with two compatibility shims.

- scipy >= 1.2 removed scipy.misc.imread, which external/BB2SegNet/segment.py imports; imageio's
  imread is the documented replacement.
- precompute.py (compute_point_imgs) calls config.string(), but
  config.Config only defines str(): alias it.
- utils/reconstruction_utils.compute_uncertainty() takes np.linalg.norm(..., 2) of a NaN matrix when an
  object has no valid 3D points. MKL-backed numpy (the authors' conda setup) returns NaN there; the
  OpenBLAS numpy in this image raises "SVD did not converge". Return NaN as MKL does.
- utils/reconstruction_utils.py imports sklearn.decomposition.pca (renamed to _pca in scikit-learn 0.22).
- utils/reconstruction_utils.get_center_point() fits a 2-component PCA on an object's 3D points and fails
  (in any scikit-learn version) when the mask had fewer than 2 valid 3D points (e.g. a mask emptied by
  fix_mask_overlap); upstream only checks for None. For such objects use the median position and the
  default heading (PCA skipped), and do not extrapolate them in 3D.
Usage: python docker/run_tool.py main.py -config <cfg>
"""
import runpy
import sys

import imageio.v2
import numpy as np
import scipy.misc
import sklearn.decomposition._pca

scipy.misc.imread = imageio.v2.imread
sys.modules['sklearn.decomposition.pca'] = sklearn.decomposition._pca

from config import Config  # noqa: E402
from tracker import reconstruction_tracking  # noqa: E402  (imports BB2SegNet, needs the imread shim)
from utils import reconstruction_utils  # noqa: E402
Config.string = Config.str
_compute_uncertainty = reconstruction_utils.compute_uncertainty


def compute_uncertainty(point, calibration_params, output_covar=False):
    try:
        return _compute_uncertainty(point, calibration_params, output_covar)
    except np.linalg.LinAlgError:
        return np.full((3, 3), np.nan) if output_covar else np.nan


reconstruction_utils.compute_uncertainty = compute_uncertainty
_extrapolate = reconstruction_tracking.extrapolate_terminated_track


def extrapolate_terminated_track(config, tracks, *args, **kwargs):
    start_step, reference_id = args[6], args[7]
    points = tracks.get_attribute(start_step, reference_id, 'global_points')
    if points is None or len(points) < 2:
        return None
    return _extrapolate(config, tracks, *args, **kwargs)


reconstruction_tracking.extrapolate_terminated_track = extrapolate_terminated_track
_get_center_point = reconstruction_utils.get_center_point


def get_center_point(config, points, object_class, past_points=None):
    points = np.asarray(points)
    if len(points) >= 2:
        return _get_center_point(config, points, object_class, past_points)
    center = np.median(points, axis=0) if len(points) else np.full(3, np.nan)
    return np.array((center[0], center[1], center[2], np.pi / 2))


reconstruction_utils.get_center_point = get_center_point
reconstruction_tracking.get_center_point = get_center_point
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name='__main__')
