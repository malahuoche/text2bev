import torch
import torch.nn as nn
import torch.nn.functional as F
from contextlib import nullcontext



class TemplateAwareSemanticPriorHead(nn.Module):
    """
    Template-aware semantic prior head

    输入:
        f_map:      [B, C_map, H, W]   OSM 地图特征
        text_feats: [B, D] 或 [B, L, D]  文本编码输出（如 BERT/LLM）
        G_match:    [B, 1, H, W]       从几何 volume M(x,y,θ) 压缩得到的几何 summary
                                       (例如在 θ 上做 logsumexp 或 mean)

    输出:
        prior_sem_logits: [B, H, W]    对应地图网格上每个 (x,y) 的语义 log-先验，
                                       后续在外面加到 M 上:
                                       logits = M + w_sem * prior_sem_logits.unsqueeze(1)
    """
    def __init__(self,
                 map_channels: int,
                 text_dim: int,
                 hidden_dim: int = 256,
                 pooling: str = "attn"):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.pooling = pooling

        # 把 map + G_match 融合成一个 hidden_dim 维度的特征
        # 输入通道 = C_map + 1
        self.map_geo_proj = nn.Conv2d(
            in_channels=map_channels + 1,
            out_channels=hidden_dim,
            kernel_size=1
        )

        # 文本特征 -> 与 map_geo 同一维度的 query 向量
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        # 简单的 token 注意力池化；pooling="mean" 时可回退到原逻辑
        self.text_attn = nn.Linear(text_dim, 1)

        # 只基于 map+geometry 的 spatial bias 分支（与 text 无关）
        self.spatial_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, kernel_size=1)  # 输出 [B,1,H,W]
        )

    def forward(self,
                f_map: torch.Tensor,
                text_feats: torch.Tensor,
                G_match: torch.Tensor) -> torch.Tensor:
        """
        f_map:      [B, C_map, H, W]
        text_feats: [B, D] 或 [B, L, D]
        G_match:    [B, 1, H, W]

        return:
            prior_sem_logits: [B, H, W]
        """
        B, C_map, H, W = f_map.shape

        # 1) map + geometry summary 融合
        #    在 channel 维拼接: [B, C_map+1, H, W]
        x = torch.cat([f_map, G_match], dim=1)
        # print("f_map shape: ", x.shape)
        phi = self.map_geo_proj(x)  # [B, hidden_dim, H, W]

        # 2) 文本特征 -> 全局向量
        if text_feats.dim() == 3:
            # [B, L, D] 文本 token，默认用注意力池化；pooling="mean" 可回退
            if self.pooling == "mean":
                text_feats = text_feats.mean(dim=1)
            else:
                # print("Using attention pooling for text features")
                attn_logits = self.text_attn(text_feats).squeeze(-1)
                attn_weights = torch.softmax(attn_logits, dim=1)
                text_feats = (attn_weights.unsqueeze(-1) * text_feats).sum(dim=1)

        q = self.text_proj(text_feats)          # [B, hidden_dim]
        q = F.normalize(q, dim=-1)              # 归一化有助于稳定点积范围

        # 3) 计算 map+geometry 特征与文本向量在每个 (x,y) 的相似度
        #    score(x,y) = <phi(x,y), q>
        phi_norm = F.normalize(phi, dim=1)      # [B, hidden_dim, H, W]
        score = (phi_norm * q[:, :, None, None]).sum(dim=1)  # [B, H, W]

        # 4) 只依赖 map+geometry 的 bias 分支
        spatial_logits = self.spatial_head(phi).squeeze(1)   # [B, H, W]

        # 5) 合成最终的语义 log-先验
        prior_sem_logits = score + 0.3 * spatial_logits     # [B, H, W]
        # prior_sem_logits = score      

        # 不做 softmax，交给外面和 M 一起统一 softmax
        return prior_sem_logits


class SemanticPriorHead(nn.Module):
    """
    输入：
        f_map: [B, C, H, W]  地图特征
        text_feats: [B, L, D] 或 [B, D] 文本特征（BERT / GPT encoder）
    输出：
        log_prior_sem: [B, H, W]  语义 log prior（未归一化 or 已归一化都可以）
    """
    def __init__(self, map_channels: int, text_dim: int,
                 hidden_dim: int = 256, num_heads: int = 4, learnable_tau: bool = True,init_tau: float = 1.0):
        super().__init__()
        self.hidden_dim = hidden_dim

        # 把 map / text 都投影到同一个 d_model 空间
        self.map_proj = nn.Conv2d(map_channels, hidden_dim, kernel_size=1)
        self.text_proj = nn.Linear(text_dim, hidden_dim)

        # cross-attention：让 "每个地图位置" 去 attend 文本
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,  # [B, N, C]
        )

        # 小的 head：把 attended map feature 变成一个 scalar logit
        self.head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, kernel_size=1)  # -> [B,1,H,W]
        )
        if learnable_tau:
            self.log_tau = nn.Parameter(torch.log(torch.tensor(init_tau)))
        else:
            self.register_buffer("log_tau", torch.log(torch.tensor(init_tau)))
    @property
    def tau(self):
        return torch.exp(self.log_tau)
    def forward(self, f_map: torch.Tensor, text_feats: torch.Tensor):
        """
        f_map: [B, C, H, W]
        text_feats: [B, L, D] 或 [B, D]
        return: log_prior_sem: [B, H, W]
        """
        B, C, H, W = f_map.shape
        device_type = f_map.device.type
        autocast_ctx = (
            torch.autocast(device_type=device_type, enabled=False)
            if device_type in {"cuda", "cpu"}
            else nullcontext()
        )
        with autocast_ctx:
            f_map = f_map.float()
            text_feats = text_feats.float()

            # 1) 投影 map 特征到隐藏维度
            # [B, C, H, W] -> [B, hidden_dim, H, W]
            map_hid = self.map_proj(f_map)

            # 展平成 seq：每个 spatial 位置是一个 token
            # [B, hidden_dim, H, W] -> [B, N, hidden_dim]
            N = H * W
            map_tokens = map_hid.view(B, self.hidden_dim, N).permute(0, 2, 1)

            # 2) 处理 text_feats：支持 [B, D] 或 [B, L, D]
            if text_feats.dim() == 2:
                # [B, D] -> [B,1,D]
                text_feats = text_feats.unsqueeze(1)
            B2, L, D = text_feats.shape
            assert B2 == B, "batch size mismatch between f_map and text_feats"

            # 线性投影到 hidden_dim
            # [B, L, D] -> [B, L, hidden_dim]
            text_tokens = self.text_proj(text_feats)

            # 3) cross-attention
            #   query:  map_tokens  [B, N, hidden_dim]
            #   key/v: text_tokens  [B, L, hidden_dim]
            # 输出 attended_map: [B, N, hidden_dim]
            attended_map, _ = self.cross_attn(
                query=map_tokens, key=text_tokens, value=text_tokens
            )

            # reshape 回 feature map 形式
            # [B, N, hidden_dim] -> [B, hidden_dim, H, W]
            attended_map = attended_map.permute(0, 2, 1).view(B, self.hidden_dim, H, W)

            # 4) head：得到每个空间位置的 logit 图 [B,1,H,W]
            logits = self.head(attended_map).squeeze(1)  # [B, H, W]

            # 这里可以选择：
            #  - 直接返回 logits，当作 "un-normalized log prior"
            #  - 或者在 H,W 上做 log-softmax，得到 "真正意义上的 log_prob"
            log_prior_sem = F.log_softmax(logits.view(B, -1), dim=-1).view(B, H, W)
            # Force FP32 semantics to avoid AMP underflow/overflow.
            log_prior_sem = torch.nan_to_num(log_prior_sem, nan=0.0, neginf=-20.0, posinf=0.0)

        return log_prior_sem.float(), self.tau.float()