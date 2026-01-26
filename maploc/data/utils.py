# Copyright (c) Meta Platforms, Inc. and affiliates.

import numpy as np
from scipy.spatial.transform import Rotation
import json
import cv2

def crop_map(raster, xy, size, seed=None):
    h, w = raster.shape[-2:]
    state = np.random.RandomState(seed)
    top = state.randint(0, h - size + 1)
    left = state.randint(0, w - size + 1)
    raster = raster[..., top : top + size, left : left + size]
    xy -= np.array([left, top])
    return raster, xy


def random_rot90(raster, xy, heading, seed=None):
    rot = np.random.RandomState(seed).randint(0, 4)
    heading = (heading + rot * np.pi / 2) % (2 * np.pi)
    h, w = raster.shape[-2:]
    if rot == 0:
        xy2 = xy
    elif rot == 2:
        xy2 = np.array([w, h]) - 1 - xy
    elif rot == 1:
        xy2 = np.array([xy[1], w - 1 - xy[0]])
    elif rot == 3:
        xy2 = np.array([h - 1 - xy[1], xy[0]])
    else:
        raise ValueError(rot)
    raster = np.rot90(raster, rot, axes=(-2, -1))
    return raster, xy2, heading


def random_flip(image, raster, xy, heading, seed=None):
    state = np.random.RandomState(seed)
    if state.rand() > 0.5:  # no flip
        return image, raster, xy, heading
    image = image[:, ::-1]
    h, w = raster.shape[-2:]
    if state.rand() > 0.5:  # flip x
        raster = raster[..., :, ::-1]
        xy = np.array([w - 1 - xy[0], xy[1]])
        heading = np.pi - heading
    else:  # flip y
        raster = raster[..., ::-1, :]
        xy = np.array([xy[0], h - 1 - xy[1]])
        heading = -heading
    heading = heading % (2 * np.pi)
    return image, raster, xy, heading


def decompose_rotmat(R_c2w):
    R_cv2xyz = Rotation.from_euler("X", -90, degrees=True)
    rot_w2c = R_cv2xyz * Rotation.from_matrix(R_c2w).inv()
    roll, pitch, yaw = rot_w2c.as_euler("YXZ", degrees=True)
    # rot_w2c_check = R_cv2xyz.inv() * Rotation.from_euler('YXZ', [roll, pitch, yaw], degrees=True)
    # np.testing.assert_allclose(rot_w2c_check.as_matrix(), R_c2w.T, rtol=1e-6, atol=1e-6)
    # R_plane2c = Rotation.from_euler("ZX", [roll, pitch], degrees=True).as_matrix()
    return roll, pitch, yaw

def load_lidar(path, dim=3):
    """Loads a pointcloud (np.ndarray) (N, 6) from path [x, y, z, intensity, laser_number, time]"""
    # Aeva: [x, y, z, intensity, Doppler, laser_number, time]
    # dtype MUST be float32 to load this properly!
    points = np.fromfile(path, dtype=np.float32).reshape((-1, dim)).astype(np.float64)
    # t = get_time_from_filename(path)
    # points[:, -1] += t
    return points

def get_description(json_file_path, image_path):
    # 读取 JSON 文件
    with open(json_file_path, 'r') as f:
        data = json.load(f)

    # 提取关键信息
    image_path_parts = image_path.split('/')
    folder_name = image_path_parts[-3]  # 获取 boreas-2021-03-02-13-38
    subfolder_name = image_path_parts[-2]  # 获取 camera_512
    file_name = image_path_parts[-1]  # 获取 1614710326410414.png

    # 获取描述内容
    description = data.get(folder_name, {}).get(subfolder_name, {}).get(file_name, None)
    return description
def apply_affine_to_points(pts_uv, M):
    """ pts_uv: (N,2) 或 (2,)；返回旋转后的 (N,2) """
    pts = np.atleast_2d(pts_uv).astype(np.float32)
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    pts_h = np.hstack([pts, ones])              # (N,3)
    out = (M @ pts_h.T).T                       # (N,2)
    return out if pts_uv.ndim > 1 else out[0]
def crop_vehicle_front_view(raster, uv_center, yaw, crop_depth=64, crop_width=129):
    """
    从地图中裁剪出车辆前方矩形区域。
    
    参数：
        raster: H×W×3 的地图图像 (numpy array)
        uv_center: [u, v] 车辆中心坐标（像素）
        yaw: 车辆朝向角（deg），顺时针为正，0 表示车辆朝向 y 轴负方向
        crop_depth: 裁剪区域沿车辆前方方向的长度（像素）
        crop_width: 裁剪区域横向宽度（像素）
        
    返回：
        cropped_img: 裁剪出的区域图像
        box_pts: 裁剪区域四个顶点坐标（用于可视化）
    """
    h, w = raster.shape[:2]
    u, v = uv_center
    yaw_rad = np.deg2rad(yaw)
    # 车辆前方矩形区域中心在车辆中心前方 crop_depth/2
    # front_offset = np.array([np.cos(yaw - np.pi/2 ), np.sin(yaw - np.pi/2 )]) * (crop_depth/2)
    front_offset = np.array([np.sin(yaw_rad), -np.cos(yaw_rad)]) * (crop_depth / 2.0)
    center = np.array([u,v])
    center_front = np.array([u, v]) + front_offset
    c = center_front
    angle_rad = yaw_rad # 你的dir_vec是yaw-90°，所以旋转同样角度
    angle_deg = yaw
    center = tuple(center)  # 矩形中心

    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0) # 负号是为了图像坐标系
    raster_hwc = np.transpose(raster, (1, 2, 0))  # [H, W, C]
    H, W, C = raster_hwc.shape
    rotated_hwc = cv2.warpAffine(raster_hwc, M, (W, H),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0,0,0))
    rotated_chw = np.transpose(rotated_hwc, (2, 0, 1))  # [C, H, W]
    crop_raster = rotated_chw


    raster = rotated_chw
    c_x ,c_y = int(center[0]),int(center[1])
    center_vehicle = np.array([u, v], dtype=np.float32)

    uv_center_rot = apply_affine_to_points(center_vehicle, M)   # 车辆中心的新坐标
    uv_front_rot  = apply_affine_to_points(center_front,   M)   # 前方中心的新坐标

    # c_x ,c_y = int(uv_center_rot[0]),int(uv_center_rot[1])
    c_x ,c_y = int(uv_front_rot[0]),int(uv_front_rot[1])

    # crop_height = 128  # 前后深度
    # crop_width  = 256 # 左右宽度
    half_h = crop_depth // 2
    half_w = crop_width // 2
     # # 半尺寸
    v_min = c_y - half_h
    v_max = c_y + half_h 
    u_min = c_x - half_w
    u_max = c_x + half_w

    # u_max += 1 
    # v_max += 1 
        

    # # 防止越界
    # v_min = max(0, v_min)
    # v_max = min(rotated_chw.shape[1], v_max)
    # u_min = max(0, u_min)
    # u_max = min(rotated_chw.shape[2], u_max)
    pad_top = max(0, -v_min)
    pad_left = max(0, -u_min)
    pad_bottom = max(0, v_max - H)
    pad_right = max(0, u_max - W)

    # 先 padding
    # if pad_top or pad_bottom or pad_left or pad_right:
    rotated_chw_padded = np.pad(
        rotated_chw,
        ((0, 0),
            (pad_top, pad_bottom),
            (pad_left, pad_right)),
        mode="constant",
        constant_values=0
    )
   

    v_min_p = v_min + pad_top
    v_max_p = v_max + pad_top
    u_min_p = u_min + pad_left
    u_max_p = u_max + pad_left

    crop_raster = rotated_chw_padded[:, v_min_p:v_max_p, u_min_p:u_max_p]
    # print(crop_raster.shape)

    # crop_raster = rotated_chw[:, v_min:v_max, u_min:u_max]  # [C, H, W]


    # assert crop_raster.shape[0] == crop_depth and rotated_chw.shape[1] == crop_width, \
    #     f"Got crop shape {crop_raster.shape[:2]}, expected ({crop_depth}, {crop_width})"
    

        # ---------- 关键部分：把裁剪框的四个角点变回原始 raster 坐标 ----------
    # 旋转后坐标系下的四个顶点（注意是 (u, v) = (x, y)）
    box_rot = np.array([
        [u_min, v_min],  # 左上
        [u_max, v_min],  # 右上
        [u_max, v_max],  # 右下
        [u_min, v_max],  # 左下
    ], dtype=np.float32)

    # 逆仿射矩阵：把“旋转后”坐标映射回“原始”坐标
    M_inv = cv2.invertAffineTransform(M)  # 2x3
    R_inv = M_inv[:, :2]                 # 2x2
    t_inv = M_inv[:, 2]                  # 2

    # box_orig[i] = R_inv @ box_rot[i] + t_inv
    box_pts = (box_rot @ R_inv.T) + t_inv  # (4,2)
    box_pts = box_pts.astype(np.float32)
    
    return crop_raster, box_pts

