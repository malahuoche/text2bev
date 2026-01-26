import torch
import torch.nn as nn
import torch.nn.functional as F

class BEVTextDistiller(nn.Module):
    """
    用 caption 的 text feature (teacher) 来蒸馏 camera BEV 的语义。
    """
    def __init__(self, bev_channels: int, txt_dim: int, hidden_dim: int = 512):
        super().__init__()
        # 把 BEV 的全局向量 [C] -> [txt_dim]
        self.proj = nn.Sequential(
            nn.Linear(bev_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, txt_dim),
        )

    def forward(self, F_cam_bev: torch.Tensor):
        """
        F_cam_bev: [B, C, H, W]  camera BEV feature
        z_txt_teacher: [B, D]    冻结好的文本特征 (BLIP / LLM+BLIP)

        return:
            loss_bt: 标量，蒸馏 loss
            z_bev:   [B, D]，投影后的 BEV 全局语义向量
        """
        B, C, H, W = F_cam_bev.shape
        # 1. 全局平均池化，把 BEV 变成一个向量
        v_bev = F_cam_bev.mean(dim=(2, 3))        # [B, C]

        # 2. 映射到 text embedding 空间
        z_bev = self.proj(v_bev)                  # [B, D]

        # 3. 单位化，做余弦相似度
        z_bev = F.normalize(z_bev, dim=-1)        # [B, D]
        # teacher 这边在外面就应该已经 no_grad + normalize 了
        # z_txt = F.normalize(z_txt_teacher, dim=-1)

        # # 4. 余弦相似度：越大越好
        # cos_sim = (z_bev * z_txt).sum(dim=-1)     # [B]
        # # 蒸馏 loss：希望 cos_sim 接近 1
        # loss_bt = 1.0 - cos_sim.mean()

        return z_bev
