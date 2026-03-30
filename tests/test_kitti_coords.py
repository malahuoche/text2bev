import os
from pathlib import Path
import numpy as np
import pytest

from maploc.data.kitti.utils import parse_gps_file, get_camera_calibration
from maploc.data.kitti.dataset import KittiDataModule
from scipy.spatial.transform import Rotation


@pytest.mark.skipif(
    not Path("/data/huikong/dongcan/dataset/kitti").exists(),
    reason="KITTI dataset path not available",
)
def test_kitti_camera_pose_roundtrip():
    # Use first frame from the configured split to validate rotation extraction
    dm = KittiDataModule({})
    dm.setup(stage="test")
    date, drive, _, _, idx = dm.splits["test"][0]
    gps_path = dm.root / date / drive / "oxts/data" / Path(idx).with_suffix(".txt")
    K, R_cam_gps, t_cam_gps = get_camera_calibration(dm.root / date, dm.cfg.camera_index)
    _, R_world_gps, t_world_gps = parse_gps_file(gps_path, dm.tile_manager.projection)

    # Forward transform (as in dataset)
    R_world_cam = R_world_gps @ R_cam_gps.T
    t_world_cam = t_world_gps - R_world_gps @ R_cam_gps.T @ t_cam_gps

    # Euler extraction (as in dataset)
    R_cv_xyz = Rotation.from_euler("YX", [-90, 90], degrees=True).as_matrix()
    R_world_cam_xyz = R_world_cam @ R_cv_xyz
    y, p, r = Rotation.from_matrix(R_world_cam_xyz).as_euler("ZYX", degrees=True)
    roll, pitch, yaw = r, -p, 90 - y
    roll_pitch_yaw = np.array([-roll, -pitch, yaw], np.float32)

    # Reconstruct rotation from extracted roll/pitch/yaw and compare
    r_rec = -roll_pitch_yaw[0]
    p_rec = -roll_pitch_yaw[1]
    y_rec = 90 - roll_pitch_yaw[2]
    R_world_cam_rec = Rotation.from_euler("ZYX", [y_rec, p_rec, r_rec], degrees=True).as_matrix() @ np.linalg.inv(R_cv_xyz)

    assert np.allclose(R_world_cam, R_world_cam_rec, atol=1e-4), "R_world_cam roundtrip mismatch"

    # Sanity: translation should remain finite
    assert np.all(np.isfinite(t_world_cam)), "Translation contains non-finite values"
