import matplotlib.pyplot as plt
import sys
from pathlib import Path
import torch
sys.path.append('/home/yc57480/depth/OrienterNet')
from maploc.demo import Demo, read_input_image
# demo = Demo(num_rotations=256, device='cpu')
# Query OpenStreetMap for this area
import numpy as np
from maploc.osm.tiling import TileManager
from maploc.osm.viz import Colormap, plot_nodes
from maploc.utils.viz_2d import plot_images
from maploc.utils.geo import BoundaryBox, Projection
from maploc.osm.download import get_osm
from maploc.osm.raster import Canvas, render_raster_map, render_raster_masks
from maploc.osm.reader import OSMData, OSMNode, OSMWay
import os
import math
import os.path as osp
import torch.nn.functional as F
from maploc.data.boreas.utils import parse_gps_file
tile_manager = TileManager.load(Path("/data/huikong/dongcan/dataset/boreas/boreastiles.pkl"))

# canvas = tiler.query(bbox)
# canvas = tile_manager.query(bbox_tile)
# 创建保存图像的目录
output_dir = "/data/huikong/dongcan/dataset"
os.makedirs(output_dir, exist_ok=True)
# 查询 TileManager 并打印每个 canvas
# 创建一个子图
fig, axes = plt.subplots()
class Calib:
    """
    Class for loading and storing calibration matrices.
    """

    def __init__(self, calib_root):
        self.P0 = np.loadtxt(osp.join(calib_root, "P_camera.txt"))
        self.T_applanix_aeva = np.eye(4)
        if osp.exists(osp.join(calib_root, "T_applanix_aeva.txt")):
            self.T_applanix_aeva = np.loadtxt(osp.join(calib_root, "T_applanix_aeva.txt"))
        self.T_applanix_lidar = np.loadtxt(osp.join(calib_root, "T_applanix_lidar.txt"))
        self.T_camera_lidar = np.loadtxt(osp.join(calib_root, "T_camera_lidar.txt"))
        self.T_radar_lidar = np.loadtxt(osp.join(calib_root, "T_radar_lidar.txt"))

    def print_calibration(self):
        print("P0:")
        print(self.P0)
        print("T_applanix_aeva:")
        print(self.T_applanix_aeva)
        print("T_applanix_lidar:")
        print(self.T_applanix_lidar)
        print("T_camera_lidar:")
        print(self.T_camera_lidar)
        print("T_radar_lidar:")
        print(self.T_radar_lidar)

def get_camera_calibration(calib_dir):
    calib_path = calib_dir  #目标路径：/home/classlab2/radiate/calib_cam_to_gps.txt
    calibration = Calib(calib_path)
    #radar的变换矩阵
    T_radar_lidar =calibration.T_radar_lidar
    T_applanix_lidar  =calibration.T_applanix_lidar 
    # 计算雷达到Lidar的逆变换矩阵
    T_lidar_radar = np.linalg.inv(T_radar_lidar)

    # 计算Applanix到Lidar的逆变换矩阵
    T_lidar_applanix = np.linalg.inv(T_applanix_lidar)

    # 计算雷达到Applanix的变换矩阵
    T_radar_applanix = np.dot(T_lidar_applanix, T_lidar_radar)

    # 提取旋转矩阵和平移向量
    R_radar_gps = T_radar_applanix[:3, :3]
    t_radar_gps = T_radar_applanix[:3, 3]
    #直接读取参数
    left_cam_calib_params = {
        "fx": 1436.89437780124,
        "fy": 1442.58498490709,
        "cx": 1218.77863491507,
        "cy": 1045.77362896196,
        "k1": 0.0144210402954516,
        "k2": -0.0148287624062537,
        "k3": 0,                      # 畸变系数 k3
        "p1": 0,                      # 畸变系数 p1
        "p2": 0,                      # 畸变系数 p2
    }
    #构建相同格式的相机字典
    #格式：
    #{'model': 'PINHOLE', 'width': 672, 'height': 376, 'params': array([337.91914489, 338.69570685, 341.73660109, 200.73597353])}
    camera = {
        "model": "PINHOLE",
        "width": 2448,                 # 图像宽度
        "height": 2048,                # 图像高度
        "params": np.array([
            left_cam_calib_params["fx"],left_cam_calib_params["fy"], left_cam_calib_params["cx"],left_cam_calib_params["cy"]])  # 内参矩阵 K
    }
    #radiate直接提供了6自由度的参数
    # # 相机的旋转参数
    # camera_rotation_params = [1.278946, -0.530201, 0.000132]

    # # 相机的平移参数
    # camera_translation_params = [0.34001, -0.06988923, 0.287893]
    # # 将旋转参数转换成旋转矩阵
    # camera_rotation = Rotation.from_euler('xyz', camera_rotation_params, degrees=False)
    # R_camera = camera_rotation.as_matrix()

    # # 平移向量直接作为 t_cam_gps
    # t_cam_gps = np.array(camera_translation_params)

    # # 组合旋转矩阵和平移向量
    # R_cam_gps = R_camera
    R_cam_gps=R_radar_gps
    t_cam_gps=t_radar_gps
    return camera, R_cam_gps, t_cam_gps

def mercatorProj(latlon,scale):
    EARTH_RAD_EQ = 6378.137 # in km
    return np.array([scale*latlon[1]*(np.pi/180.0)*EARTH_RAD_EQ, scale*EARTH_RAD_EQ*np.log(np.tan((90.0 + latlon[0]) * (np.pi/360.0)))])
data_dir = Path("/data/huikong/dongcan/dataset/boreas")

calib_path  = "/data/huikong/dongcan/dataset/boreas/boreas-2021-03-30-14-23/calib"
calib = Calib(calib_path)

gps_path = Path("/data/huikong/dongcan/dataset/boreas/boreas-2021-03-30-14-23/gps/1617128640921396.txt")
pixel_per_meter = 2
crop_size_meters = 64
max_init_error = 32

with open(gps_path, 'r') as file:
    # 读取文件的一行
    line = file.readline()
    gps_data = line.split()[-2:]
    gps_data = [float(x) for x in gps_data]
    # print(gps_data)
    # 提取一行的第三列的数字
    yaw_gps = float(line.split()[2])
    yaw_gps = math.degrees(yaw_gps)
    _, R_world_gps, t_world_gps = parse_gps_file(
        gps_path, tile_manager.projection
    )
    _, R_cam_gps, t_cam_gps = get_camera_calibration(calib_path)
    R_world_cam = R_world_gps @ R_cam_gps.T
    t_world_cam = t_world_gps - R_world_gps @ R_cam_gps.T @ t_cam_gps
    all_t_world_cam=t_world_cam.astype(np.float32)
    print(all_t_world_cam)
    latlon= parse_gps_file(gps_path)
    xy_w_init = all_t_world_cam[:2].astype(np.float64)  
    error = 0.5
    xy_w_init += error * max_init_error

bbox_tile = BoundaryBox(xy_w_init - crop_size_meters, xy_w_init + crop_size_meters)
canvas = tile_manager.query(bbox_tile)
xy_w_gt = all_t_world_cam[:2]
uv_center = canvas.to_uv(xy_w_gt)
print(uv_center)
raster = canvas.raster
from scipy.ndimage import map_coordinates
import numpy as np
from scipy.ndimage import affine_transform
import math

# def crop_vehicle_front_view(map_array, vehicle_pos, yaw_deg=1.4718156615817057, crop_size=(128,128)):
import cv2
import numpy as np

# def crop_vehicle_front_view(map_img, uv_center, yaw=1.4718156615817057, crop_depth=64, ppm=2):
def crop_vehicle_front_view(raster, uv_center, yaw=1.3420887595792308, crop_depth=64, crop_width=128):
    """
    从地图中裁剪出车辆前方矩形区域。
    
    参数：
        raster: H×W×3 的地图图像 (numpy array)
        uv_center: [u, v] 车辆中心坐标（像素）
        yaw: 车辆朝向角（弧度），逆时针为正，0 表示车辆朝向 x 轴正方向
        crop_depth: 裁剪区域沿车辆前方方向的长度（像素）
        crop_width: 裁剪区域横向宽度（像素）
        
    返回：
        cropped_img: 裁剪出的区域图像
        box_pts: 裁剪区域四个顶点坐标（用于可视化）
    """
    h, w = raster.shape[:2]
    u, v = uv_center

    # 车辆前方矩形区域中心在车辆中心前方 crop_depth/2
    front_offset = np.array([np.cos(yaw - np.pi/2 ), np.sin(yaw - np.pi/2 )]) * (crop_depth/2)
    center_front = np.array([u, v]) + front_offset

    print(center_front)
    c = center_front
    angle = np.degrees(yaw - np.pi + np.pi/8)  # 你的dir_vec是yaw-90°，所以旋转同样角度
    center = tuple(c)  # 矩形中心
    M = cv2.getRotationMatrix2D(center, -angle, 1.0)  # 负号是为了图像坐标系
    raster_hwc = np.transpose(raster, (1, 2, 0))  # [H, W, C]
    H, W, C = raster_hwc.shape
    rotated_hwc = cv2.warpAffine(raster_hwc, M, (W, H),
                             flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=(0,0,0))
    rotated_chw = np.transpose(rotated_hwc, (2, 0, 1))  # [C, H, W]


    raster = rotated_chw
    c_x ,c_y = int(center[0]),int(center[1])
    crop_height = 256  # 前后深度
    crop_width  = 256 # 左右宽度
    half_h = crop_height // 2
    half_w = crop_width // 2
     # # 半尺寸
    v_min = c_y - half_h
    v_max = c_y + half_h // 2
    u_min = c_x - half_w
    u_max = c_x + half_w

    # 防止越界
    v_min = max(0, v_min)
    v_max = min(rotated_chw.shape[1], v_max)
    u_min = max(0, u_min)
    u_max = min(rotated_chw.shape[2], u_max)
    crop_raster = rotated_chw[:, v_min:v_max, u_min:u_max]  # [C, H, W]


    # c = center_front
    # # 车辆朝向向量（沿车辆正前方）
    # dir_vec = np.array([np.cos(yaw - np.pi/2), np.sin(yaw - np.pi/2)])

    # # 横向向量（垂直车辆方向）
    # side_vec = np.array([-dir_vec[1], dir_vec[0]])

    # # 半尺寸
    # half_depth = crop_depth / 2
    # half_width = crop_width / 2

    # top_right     = c + dir_vec * half_depth + side_vec * half_width
    # top_left      = c + dir_vec * half_depth - side_vec * half_width
    # bottom_right  = c - dir_vec * half_depth + side_vec * half_width
    # bottom_left   = c - dir_vec * half_depth - side_vec * half_width

    # print(top_left,top_right,bottom_left,bottom_right)

    # all_points = np.stack([top_right, top_left, bottom_right, bottom_left])
    # u_min = int(np.min(all_points[:,0]))
    # u_max = int(np.max(all_points[:,0]))
    # v_min = int(np.min(all_points[:,1]))
    # v_max = int(np.max(all_points[:,1]))

    # # 避免越界
    # u_min = max(0, u_min)
    # v_min = max(0, v_min)
    # u_max = min(raster.shape[2]-1, u_max)  # W
    # v_max = min(raster.shape[1]-1, v_max)  # H

    # # CHW 格式裁剪
    # crop_raster = raster[:, v_min:v_max, u_min:u_max]

    return crop_raster

# --------- 测试 ---------


crop_raster = crop_vehicle_front_view(raster, uv_center)
print(crop_raster.shape)

# crop_raster = raster
# map_viz = Colormap.apply_lines(canvas.raster)
map_viz = Colormap.apply_lines(crop_raster)
# plot_images([map_viz], titles=["OpenStreetMap raster"])
# plot_nodes(1, canvas.raster[2], fontsize=6, size=10)
# 保存图像
output_path = os.path.join(output_dir, f"crop.png")
axes.clear()
image_tensor=plot_images([map_viz], titles=["OpenStreetMap raster"])
# print("Image Tensor:")
# print(image_tensor[0])
# print("Image Tensor Shape:", image_tensor[0].size())

plot_nodes(0, canvas.raster[2], fontsize=6, size=10)
# plt.scatter(uv_center[0], uv_center[1],color = 'red',s =40, marker = 'o')
# plt.scatter(127.19219766, 164.76588735,color = 'blue',s =40, marker = 'o')
# plt.scatter(153.03819593, 89.21203675,color = 'yellow',s =40, marker = 'o')
# plt.scatter(89.35144956, 95.53646059,color = 'yellow',s =40, marker = 'o')
# plt.scatter(165.68704363, 216.58552949,color = 'yellow',s =40, marker = 'o')
# plt.scatter(102.00029726, 222.90995333,color = 'yellow',s =40, marker = 'o')
plt.savefig(output_path)

        


