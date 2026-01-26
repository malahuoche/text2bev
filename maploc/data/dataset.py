
# Copyright (c) Meta Platforms, Inc. and affiliates.

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional
import torch
import torchvision
import numpy as np
from scipy.ndimage import rotate
import torch
import torch.utils.data as torchdata
import torchvision.transforms as tvf
from omegaconf import DictConfig, OmegaConf
import cv2
from ..models.utils import deg2rad, rotmat2d
from ..osm.tiling import TileManager
from ..utils.geo import BoundaryBox
from ..utils.io import read_image
from ..utils.wrappers import Camera
from ..utils.MLLM_utils import SceneDescription
from .image import pad_image, rectify_image, resize_image
from .utils import decompose_rotmat, random_flip, random_rot90, get_description, crop_vehicle_front_view
from PIL import Image
import sys
from pathlib import Path
import matplotlib.pyplot as plt
sys.path.append('/home/classlab2/root/OrienterNet')
from maploc.osm.viz import Colormap, plot_nodes
from maploc.utils.viz_2d import plot_images
from torchvision import transforms
from PIL import Image
from torchvision.transforms import ToPILImage
import math
from PIL import Image, ImageStat
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
from transformers import MllamaForConditionalGeneration, AutoProcessor, Qwen2VLForConditionalGeneration, AutoTokenizer
from qwen_vl_utils import process_vision_info
import torch
from maploc.osm.viz import Colormap, plot_nodes
import os
class MapLocDataset(torchdata.Dataset):
    default_cfg = {
        "seed": 0,
        "accuracy_gps": 15,
        "random": True,
        "num_threads": None,
        # map
        "num_classes": None,
        "pixel_per_meter": "???",
        "crop_size_meters": "???",
        "max_init_error": "???",
        "max_init_error_rotation": None,
        "init_from_gps": False,
        "return_gps": False,
        "force_camera_height": None,
        # pose priors
        "add_map_mask": False,
        "mask_radius": None,
        "mask_pad": 1,
        "prior_range_rotation": None,
        # image preprocessing
        "target_focal_length": None,
        "reduce_fov": None,
        "resize_image": None,
        "pad_to_square": False,  # legacy
        "pad_to_multiple": 32,
        "rectify_pitch": True,
        # captions
        "caption_json_path": "/home/yc57480/OpenEMMA-main/merged.json",
        "augmentation": {
            "rot90": False,
            "flip": False,
            "image": {
                "apply": False,
                "brightness": 0.5,
                "contrast": 0.4,
                "saturation": 0.4,
                "hue": 0.5 / 3.14,
            },
        },
    }

    def __init__(
        self,
        stage: str,
        cfg: DictConfig,
        names: List[str],
        data: Dict[str, Any],
        image_dirs: Dict[str, Path],
        tile_managers: Dict[str, TileManager],
        image_ext: str = "",
    ):
        self.stage = stage
        self.cfg = deepcopy(cfg)
        self.data = data
        self.image_dirs = image_dirs
        self.tile_managers = tile_managers
        self.names = names
        self.image_ext = image_ext

        # 加载 BLIP 模型和处理器
        print("Loading BLIP model and processor...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # self.processor = BlipProcessor.from_pretrained(
        #     "/home/dongcan/depth/OrienterNet/maploc/Salesforce/blip-image-captioning-base"
        # )
        # self.model = BlipForConditionalGeneration.from_pretrained(
        #     "/home/dongcan/depth/OrienterNet/maploc/Salesforce/blip-image-captioning-base"
        # )
        # self.model = Qwen2VLForConditionalGeneration.from_pretrained("/home/dongcan/OpenEMMA-main/Qwen2-VL-7B-Instruct", torch_dtype=torch.bfloat16, device_map="auto")
        # self.processor = AutoProcessor.from_pretrained("/home/dongcan/OpenEMMA-main/Qwen2-VL-7B-Instruct")
        self.tokenizer = None

        tfs = []
        if stage == "train" and cfg.augmentation.image.apply:
            args = OmegaConf.masked_copy(
                cfg.augmentation.image, ["brightness", "contrast", "saturation", "hue"]
            )
            tfs.append(tvf.ColorJitter(**args))
        self.tfs = tvf.Compose(tfs)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        if self.stage == "train" and self.cfg.random:
            seed = None
        else:
            seed = [self.cfg.seed, idx]
        (seed,) = np.random.SeedSequence(seed).generate_state(1)

        scene, seq, name = self.names[idx]
        if self.cfg.init_from_gps:
            # print("Keys available in self.data:", self.data.keys())
            latlon_gps = self.data["gps_position"][idx][-2:].clone().numpy()
            # print(latlon_gps)
            xy_w_init = self.tile_managers[scene].projection.project(latlon_gps)
        else:
            xy_w_init = self.data["t_c2w"][idx][:2].clone().double().numpy()

        if "shifts" in self.data:
            yaw = self.data["roll_pitch_yaw"][idx][-1]
            R_c2w = rotmat2d((90 - yaw) / 180 * np.pi).float()
            error = (R_c2w @ self.data["shifts"][idx][:2]).numpy()
        else:
            error = np.random.RandomState(seed).uniform(-1, 1, size=2)
        xy_w_init += error * self.cfg.max_init_error

        bbox_tile = BoundaryBox(
            xy_w_init - self.cfg.crop_size_meters,
            xy_w_init + self.cfg.crop_size_meters,
        )
        return self.get_view(idx, scene, seq, name, seed, bbox_tile)

    def get_view(self, idx, scene, seq, name, seed, bbox_tile):
        data = {
            "index": idx,
            "name": name,
            "scene": scene,
            "sequence": seq,
        }
        cam_dict = self.data["cameras"][scene][seq][self.data["camera_id"][idx]]
        cam = Camera.from_dict(cam_dict).float()

        if "roll_pitch_yaw" in self.data:
            roll, pitch, yaw = self.data["roll_pitch_yaw"][idx].numpy()
        else:
            roll, pitch, yaw = decompose_rotmat(self.data["R_c2w"][idx].numpy())
        # image = read_image(self.image_dirs[scene] / (name + self.image_ext))
        #加上雷达
        image_path = str(self.image_dirs[scene] / (name + self.image_ext))
        # print(image_path)
        # camera_image_path,radar_image_path = self.get_sensor_image_path(image_path, self.sensor_type)

        camera_image_path = image_path.replace("/radar/cart", "/camera_512")
        radar_image_path = image_path.replace("/cart", "/cart")
        camera_image = read_image(Path(camera_image_path))
        radar_image = read_image(Path(radar_image_path))

        #推理
        #MLLM
        # with torch.no_grad():
        #     caption = SceneDescription(camera_image_path, self.processor, self.model, self.tokenizer)
        #从json里直接读
        
        caption_path = self.cfg.get("caption_json_path", None)
        caption = ""
        if caption_path:
            caption = get_description(json_file_path=caption_path, image_path=camera_image_path)

        
        # inputs = self.processor(camera_image, return_tensors="pt")
        # with torch.no_grad():
        #     out = self.model.generate(**inputs)
        #     caption = self.processor.decode(out[0], skip_special_tokens=True)
        # print(image_path)
        # print(caption)

        
        # camera_image_path = image_path.replace("/radar/cart", "/camera_new_r")
        # #oxford
        # # camera_image_path = image_path.replace("/cart", "/image_new_r2")  
        # radiate
        # camera_image_path = image_path.replace("Navtech_Cartesian", "zed_left_new")
        #boreas      
        if "plane_params" in self.data:
            # transform the plane parameters from world to camera frames
            plane_w = self.data["plane_params"][idx]
            data["ground_plane"] = torch.cat(
                [rotmat2d(deg2rad(torch.tensor(yaw))) @ plane_w[:2], plane_w[2:]]
            )
        if self.cfg.force_camera_height is not None:
            data["camera_height"] = torch.tensor(self.cfg.force_camera_height)
        elif "camera_height" in self.data:
            data["camera_height"] = self.data["height"][idx].clone()

        # raster extraction
        canvas = self.tile_managers[scene].query(bbox_tile)
        xy_w_gt = self.data["t_c2w"][idx][:2].numpy()
        uv_gt = canvas.to_uv(xy_w_gt)
        uv_init = canvas.to_uv(bbox_tile.center)
        raster = canvas.raster  # C, H, W

        #======截取bev区域的地图=======
        crop_raster,box_pts= crop_vehicle_front_view(raster,uv_gt,yaw)
        
        # print(crop_raster.shape)
        # import matplotlib.pyplot as plt
        # img = crop_raster
        # map_viz = Colormap.apply_lines(raster)
        # image_tensor=plot_images([map_viz], titles=["OpenStreetMap raster"])
        # plot_nodes(0, canvas.raster[2], fontsize=6, size=10)
        # plt.scatter(uv_gt[0], uv_gt[1],color = 'red',s =40, marker = 'o')
        # # ----- 在原始 raster 上画出裁剪框 -----
        # # 取出四个角点的坐标
        # xs = box_pts[:, 0]
        # ys = box_pts[:, 1]

        # # 闭合多边形（把第一个点再接回去）
        # xs_closed = np.append(xs, xs[0])
        # ys_closed = np.append(ys, ys[0])

        # # 画框
        # plt.plot(xs_closed, ys_closed, linewidth=2, color='cyan')  # 颜色随便换
        # #=====map上画箭头 测试角度
        # u, v = uv_gt  # 当前点s
        # length = 20   # 箭头长度，可根据图像比例调
        # print(yaw)
        # yaw_r = np.deg2rad(yaw)
        # dx = np.sin(yaw_r) * length
        # dy = -np.cos(yaw_r) * length
        # plt.arrow(u, v, dx, dy, color='red', width=1, head_width=5, head_length=5)
        # #==========
        # radar_name = os.path.splitext(os.path.basename(radar_image_path))[0]
        # save_dir = "/data/huikong/dongcan/test_crop"
        # os.makedirs(save_dir, exist_ok=True)
        # save_path = os.path.join(save_dir, f"{radar_name}.png")
        # plt.savefig(save_path)
        #======截取bev区域的地图=======

        # # Map augmentations
        # heading = np.deg2rad(90 - yaw)  # fixme
        # if self.stage == "train":
        #     if self.cfg.augmentation.rot90:
        #         raster, uv_gt, heading = random_rot90(raster, uv_gt, heading, seed)
        #     if self.cfg.augmentation.flip:
        #         image, raster, uv_gt, heading = random_flip(
        #             image, raster, uv_gt, heading, seed
        #         )
        # yaw = 90 - np.rad2deg(heading)  # fixme

        # image, valid, cam, roll, pitch = self.process_image(
        #     image, cam, roll, pitch, seed
        # )
        image = camera_image
        camera_image, valid, cam, roll, pitch = self.process_image(
            image, cam, roll, pitch, seed 
        )  
        image = radar_image
        radar_image, valid_radar, cam, roll, pitch = self.process_image(
            image, cam, roll, pitch, seed
        )           

        # Create the mask for prior location
        if self.cfg.add_map_mask:
            data["map_mask"] = torch.from_numpy(self.create_map_mask(canvas))

        if self.cfg.max_init_error_rotation is not None:
            if "shifts" in self.data:
                error = self.data["shifts"][idx][-1]
            else:
                error = np.random.RandomState(seed + 1).uniform(-1, 1)
                error = torch.tensor(error, dtype=torch.float)
            yaw_init = yaw + error * self.cfg.max_init_error_rotation
            range_ = self.cfg.prior_range_rotation or self.cfg.max_init_error_rotation
            data["yaw_prior"] = torch.stack([yaw_init, torch.tensor(range_)])

        if self.cfg.return_gps:
            gps = self.data["gps_position"][idx][-2:].numpy()
            xy_gps = self.tile_managers[scene].projection.project(gps)
            data["uv_gps"] = torch.from_numpy(canvas.to_uv(xy_gps)).float()
            data["accuracy_gps"] = torch.tensor(
                min(self.cfg.accuracy_gps, self.cfg.crop_size_meters)
            )

        if "chunk_index" in self.data:
            data["chunk_id"] = (scene, seq, self.data["chunk_index"][idx])

        return {
            **data,
            # "image": image,
            "image": camera_image,
            "radar_image":radar_image,
            "caption":caption,
            "valid": valid,
            "camera": cam,
            "canvas": canvas,
            "map": torch.from_numpy(np.ascontiguousarray(raster)).long(),
            "c_map": torch.from_numpy(np.ascontiguousarray(crop_raster)).long(),
            "uv": torch.from_numpy(uv_gt).float(),  # TODO: maybe rename to uv?
            "uv_init": torch.from_numpy(uv_init).float(),  # TODO: maybe rename to uv?
            "roll_pitch_yaw": torch.tensor((roll, pitch, yaw)).float(),
            "pixels_per_meter": torch.tensor(canvas.ppm).float(),
        }
    def process_image(self, image, cam, roll, pitch, seed):
        max_value = np.max(image)
        image = (
            torch.from_numpy(np.ascontiguousarray(image))
            .permute(2, 0, 1)
            .float()
            .div_(255)
        )
        # image, valid = rectify_image(
        #     image, cam, roll, pitch if self.cfg.rectify_pitch else None
        # )
        valid = torch.ones_like(image[0], dtype=torch.bool)
        roll = 0.0
        if self.cfg.rectify_pitch:
            pitch = 0.0

        # if self.cfg.target_focal_length is not None:
        #     # resize to a canonical focal length
        #     factor = self.cfg.target_focal_length / cam.f.numpy()
        #     size = (np.array(image.shape[-2:][::-1]) * factor).astype(int)
        #     # size=int(size)
        #     # image, _, cam, valid = resize_image(image, size, camera=cam, valid=valid)
        #     size_out = self.cfg.resize_image
        #     if size_out is None:
        #         # round the edges up such that they are multiple of a factor
        #         stride = self.cfg.pad_to_multiple
        #         size_out = (np.ceil((size / stride)) * stride).astype(int)
        #     # crop or pad such that both edges are of the given size
        #     image, valid, cam = pad_image(
        #         image, size_out, cam, valid, crop_and_center=True
        #     )
        # if self.cfg.resize_image is not None:
        #     image, _, cam, valid = resize_image(
        #         image, self.cfg.resize_image, fn=max, camera=cam, valid=valid
        #     )
        #     if self.cfg.pad_to_square:
        #         # pad such that both edges are of the given size
        #         image, valid, cam = pad_image(image, self.cfg.resize_image, cam, valid)

        # if self.cfg.reduce_fov is not None:
        #     h, w = image.shape[-2:]
        #     f = float(cam.f[0])
        #     fov = np.arctan(w / f / 2)
        #     w_new = round(2 * f * np.tan(self.cfg.reduce_fov * fov))
        #     image, valid, cam = pad_image(
        #         image, (w_new, h), cam, valid, crop_and_center=True
        #     )

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            image = self.tfs(image)
        return image, valid, cam, roll, pitch

    def create_map_mask(self, canvas):
        map_mask = np.zeros(canvas.raster.shape[-2:], bool)
        radius = self.cfg.mask_radius or self.cfg.max_init_error
        mask_min, mask_max = np.round(
            canvas.to_uv(canvas.bbox.center)
            + np.array([[-1], [1]]) * (radius + self.cfg.mask_pad) * canvas.ppm
        ).astype(int)
        map_mask[mask_min[1] : mask_max[1], mask_min[0] : mask_max[0]] = True
        return map_mask
