# ------------------------------
# BEV -> Text 投影头
# ------------------------------
import torch.nn as nn
import torch.nn.functional as F
class BEV2TextProjector(nn.Module):
    def __init__(self, bev_dim, text_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(bev_dim, bev_dim),
            nn.ReLU(),
            nn.Linear(bev_dim, text_dim)
        )

    def forward(self, bev_feat):
        return self.mlp(bev_feat)  # [B, text_dim]
    

class Caption2BEVProjector(nn.Module):
    def __init__(self, query_dim, bev_dim):
        super().__init__()
        # MLP 投影到 BEV 维度
        self.mlp = nn.Sequential(
            nn.Linear(query_dim, query_dim),
            nn.ReLU(),
            nn.Linear(query_dim, bev_dim)
        )

    def forward(self, q_out, H, W):
        """
        q_out: [B, N, C_q]
        H, W: BEV 高宽
        返回: [B, C_bev, H, W]
        """
        B, N, _ = q_out.shape
        bev_feat = self.mlp(q_out)            # [B, N, C_bev]
        # reshape到 BEV 网格
        C_bev = bev_feat.shape[-1]

        if N != H*W:
            # query数量 != BEV 网格数时，用插值
            bev_feat = bev_feat.permute(0, 2, 1)  # [B, C_bev, N]
            bev_feat = F.interpolate(bev_feat.unsqueeze(-1), size=(H*W,), mode='linear', align_corners=False)
            bev_feat = bev_feat.squeeze(-1)
        else:
            bev_feat = bev_feat.permute(0, 2, 1)  # [B, C_bev, N]

        bev_feat = bev_feat.view(B, C_bev, H, W)  # [B, C_bev, H, W]
        return bev_feat