import torch
import torch.nn as nn
from transformers import Blip2Processor, Blip2ForConditionalGeneration
import torch.nn.functional as F

    
class FiLMParameterGenerator(nn.Module):
    """
    从文本特征 ft 生成调制参数 γm 和 βm。
    """
    def __init__(self, text_dim, feature_dim):
        super().__init__()
        # F^1_m (生成 gamma): 映射到 feature_dim
        self.gamma_mlp = nn.Sequential(
            nn.Linear(text_dim, feature_dim * 2), # 增加维度以增强容量
            nn.LeakyReLU(inplace=True),
            nn.Linear(feature_dim * 2, feature_dim)
        )
        # F^2_m (生成 beta): 映射到 feature_dim
        self.beta_mlp = nn.Sequential(
            nn.Linear(text_dim, feature_dim * 2),
            nn.LeakyReLU(inplace=True),
            nn.Linear(feature_dim * 2, feature_dim)
        )

    def forward(self, ft):
        """
        Input: ft (text semantic representations) [B, TEXT_DIM]
        Output: gamma_m, beta_m [B, D, 1, 1]
        """
        gamma_m = self.gamma_mlp(ft)
        beta_m = self.beta_mlp(ft)

        # 扩展维度以进行 BEV 特征广播调制
        # [B, D] -> [B, D, 1, 1]
        return gamma_m.unsqueeze(2).unsqueeze(3), beta_m.unsqueeze(2).unsqueeze(3)
class FiLMFusionModule(nn.Module):
    """
    实现论文公式 (4)：特征调制，使用残差连接。
    xt = (1 + γm) ⊙ st + βm
    """
    def forward(self, st, gamma_m, beta_m):
        """
        Input: 
          st (BEV features) [B, D, H, W]
          gamma_m, beta_m (parameters) [B, D, 1, 1]
        Output:
          xt (Text-Guided BEV features) [B, D, H, W]
        """
        # (1 + γm) ⊙ st
        scaled_st = (1.0 + gamma_m) * st

        # + βm
        xt = scaled_st + beta_m
        return xt

class BEVQFormer(nn.Module):
    """
    简化版 Q-Former 模块，使用交叉注意力从 BEV 特征中提取固定数量的 Queries。
    """
    def __init__(self, 
                 bev_feature_dim: int = 128,  # F_bev 的通道数 C (例如 128)
                 query_dim: int = 768,   # Queries 的维度 D_q (例如 768, 匹配 Caption 维度)
                 num_queries: int = 8,  # 要提取的查询数量 N_q
                 num_layers: int = 1,   # 交叉注意力的层数
                 num_heads: int = 8):

        super().__init__()

        # 1. 可学习的 Query 令牌 (Nq, Dq)
        # 这些令牌将作为 Queries 的 Query 输入
        self.queries = nn.Parameter(torch.randn(1, num_queries, query_dim))

        # 2. BEV 特征投影 (如果 C != Dq)
        # 将 BEV 特征通道数 C 投影到 Query 维度 Dq
        if bev_feature_dim != query_dim:
            self.bev_projection = nn.Linear(bev_feature_dim, query_dim)
        else:
            self.bev_projection = nn.Identity()

        # 3. 简化 Transformer 结构 (仅包含 Cross-Attention)
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=query_dim, 
                nhead=num_heads, 
                dim_feedforward=query_dim * 4,
                batch_first=True
            )
            for _ in range(num_layers)
        ])

        # 注意：这里我们使用 TransformerEncoderLayer 来简化实现，但我们将手动注入 Cross-Attention
        self.cross_attention_modules = nn.ModuleList([
             nn.MultiheadAttention(query_dim, num_heads, batch_first=True)
             for _ in range(num_layers)
        ])

        self.norm_layers = nn.ModuleList([nn.LayerNorm(query_dim) for _ in range(num_layers)])

    def forward(self, F_bev: torch.Tensor):
        """
        Args:
            F_bev: [B, C, H, W] (BEV 特征)

        Returns:
            queries: [B, Nq, Dq] (提取出的 Queries)
        """
        B, C, H, W = F_bev.size()

        # 1. 空间展平与通道投影
        # [B, C, H, W] -> [B, H*W, C] -> [B, N_spatial, Dq]
        F_bev_flat = F_bev.flatten(2).transpose(1, 2)  # [B, H*W, C]
        F_bev_projected = self.bev_projection(F_bev_flat) # [B, N_spatial, Dq]

        # 2. 复制 Queries
        # [1, Nq, Dq] -> [B, Nq, Dq]
        queries = self.queries.expand(B, -1, -1)

        # 3. 迭代交叉注意力层
        for attn, norm in zip(self.cross_attention_modules, self.norm_layers):
            # Q: queries, K/V: F_bev_projected
            # queries attends to the BEV features
            attn_output, _ = attn(
                query=queries, 
                key=F_bev_projected, 
                value=F_bev_projected
            )

            # 使用残差连接和归一化（类似 Transformer 块）
            queries = norm(queries + attn_output)

            # 简化起见，这里省略了 MLP/FeedForward 部分，如果需要可以添加。

        # 4. 返回提取出的 Queries
        return queries
# class BEVQFormer(nn.Module):
#     def __init__(self, blip2_path="/home/yc57480/depth/OrienterNet/blip2-opt-2.7b", device="cuda"):
#         super().__init__()
#         # 1. 加载 BLIP-2 模型
#         self.model = Blip2ForConditionalGeneration.from_pretrained(
#             blip2_path,
#             torch_dtype=torch.float32,
#             device_map="auto"
#         )
#         self.processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")

#         # 2. 拿到 Q-Former & query tokens
#         self.qformer = self.model.qformer
#         self.query_tokens = self.model.query_tokens  # [1, num_queries, hidden_size]

#         # Q-Former hidden size (一般是 768)
#         self.qformer_hidden = self.qformer.config.hidden_size
#         # Vision encoder hidden size (比如 1408)，可以手动设置/推断
#         self.encoder_hidden = 1408

#         # 3. 建立投影层，把 BEV 特征映射到 Q-Former 输入维度
#         self.bev_proj = nn.Linear(in_features=128, out_features=self.encoder_hidden)
#         # self.freeze_qformer_layers(last_n=2)

#         # self.device = device
#         # self.to(device)
#     def freeze_qformer_layers(self, last_n=2):
#         # 冻结所有参数
#         for param in self.qformer.parameters():
#             param.requires_grad = False
#         # 解冻最后 last_n 层
#         for layer in self.qformer.encoder.layer[-last_n:]:
#             for param in layer.parameters():
#                 param.requires_grad = True
#         self.query_tokens.requires_grad = False
#         # 投影层保持可训练
#         for param in self.bev_proj.parameters():
#             param.requires_grad = True

#     def forward(self, bev_feat):
#         """
#         bev_feat: [B, C_bev, H, W]
#         return: queries_out [B, num_queries, qformer_hidden]
#         """
#         B, C, H, W = bev_feat.shape

#         # (1) 下采样 BEV 特征，保证 flatten 后维度和 encoder_hidden 对齐
#         bev_small = F.adaptive_avg_pool2d(bev_feat, (16, 32))   # -> [B, 128, 32, 44]
#         B, C, H, W = bev_small.shape
#         bev_flat = bev_small.flatten(2).transpose(1, 2)         # -> [B, H*W, 128]
#         bev_flat = bev_flat.to(self.bev_proj.weight.dtype) 
#         # (2) 线性投影到 encoder_hidden (1408)
#         bev_encoded = self.bev_proj(bev_flat)                   # -> [B, H*W, encoder_hidden]

#         # (3) 扩展 query tokensF
#         query_embeds = self.query_tokens.expand(B, -1, -1)      # -> [B, num_queries, hidden_dim]

#         # (4) 输入 Q-FormerF
#         # with torch.no_grad():  # 如果需要 finetune，去掉 no_grad
#         outputs = self.qformer(
#                 query_embeds=query_embeds,
#                 encoder_hidden_states=bev_encoded,
#                 encoder_attention_mask=None,
#                 return_dict=True
#             )

#         queries_out = outputs.last_hidden_state                 # -> [B, num_queries, qformer_hidden]
#         return queries_out
    
#-----caption作为输入的q-former------
class QFormer(nn.Module):
    def __init__(self, 
                 query_dim=256,         # query embedding dimension
                 num_queries=32,        # number of learnable queries
                 input_dim=768,         # 输入特征维度 (e.g. caption feature / image feature)
                 hidden_dim=256,        # transformer hidden dim
                 num_heads=8,           # attention heads
                 num_layers=4):         # transformer layers
        super().__init__()

        # learnable query embeddings
        self.query_embed = nn.Parameter(torch.randn(num_queries, query_dim))

        # projection to hidden space (保证和 transformer 的 dim 对齐)
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.query_proj = nn.Linear(query_dim, hidden_dim)

        # transformer encoder (multi-layer)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, features):
        """
        features: [B, L, input_dim]  输入特征 (可以是 caption token feature 或 image patch feature)
        return: [B, num_queries, hidden_dim]  压缩后的 query 表示
        """

        B = features.size(0)

        # (1) 投影到 transformer 的 hidden 维度
        feat_proj = self.input_proj(features)  # [B, L, H]

        # (2) 初始化 queries
        queries = self.query_embed.unsqueeze(0).expand(B, -1, -1)  # [B, Q, D]
        queries = self.query_proj(queries)  # [B, Q, H]

        # print("queries:", queries.shape)
        # print("feat_proj:", feat_proj.shape)
        # (3) 拼接 queries 和 features，送进 transformer
        #    注意：这里 queries 在前，方便后面取输出
        tokens = torch.cat([queries, feat_proj], dim=1)  # [B, Q+L, H]

        # transformer 编码
        encoded = self.transformer(tokens)  # [B, Q+L, H]

        # (4) 取前 Q 个位置，作为 query 的最终表示
        queries_out = encoded[:, :queries.size(1), :]  # [B, Q, H]


        return queries_out


class CaptionAdapterProjection(nn.Module):
    """只做 query -> BEV channel 投影"""
    def __init__(self, query_dim, bev_channels):
        super().__init__()
        self.adapter = nn.Linear(query_dim, bev_channels)

    def forward(self, queries):
        """
        queries: [B, num_queries, query_dim]
        return: queries_proj [B, num_queries, bev_channels]
        """
        queries_proj = self.adapter(queries)
        return queries_proj


class CaptionBEVAdapterFusion(nn.Module):
    """融合投影后的 queries 与 BEV feature"""
    def __init__(self, H, W,bev_channels, fusion_type="residual"):
        super().__init__()
        self.fusion_type = fusion_type
        self.H = H
        self.W = W
        if fusion_type == "concat":
            self.conv = nn.Conv2d(bev_channels*2, bev_channels, kernel_size=1)
        elif fusion_type == "cross-attention":
            self.attn = nn.MultiheadAttention(embed_dim=bev_channels, num_heads=8, batch_first=True)

    def forward(self, queries_proj, bev_feature):
        """
        queries_proj: [B, num_queries, C]
        bev_feature: [B, C, H, W]
        return: fused BEV [B, C, H, W]
        """
        B, C, H, W = bev_feature.shape
        if self.fusion_type == "residual":
            # 取平均，广播到 BEV
            queries_global = queries_proj.mean(dim=1)             # [B, C]
            queries_global = queries_global.unsqueeze(2).unsqueeze(3).expand(B, C, H, W)
            fused = bev_feature + queries_global
            return fused, queries_proj

        elif self.fusion_type == "concat":
            queries_global = queries_proj.mean(dim=1).unsqueeze(2).unsqueeze(3).expand(B, C, H, W)
            fused = torch.cat([bev_feature, queries_global], dim=1)  # [B, 2C, H, W]
            fused = self.conv(fused)
            return fused, queries_proj

        elif self.fusion_type == "cross-attention":
            # BEV 展平 [B, H*W, C]
            bev_flat = bev_feature.flatten(2).permute(0, 2, 1)  # [B, H*W, C]
            bev_attended, _ = self.attn(bev_flat, queries_proj, queries_proj)  # [B, H*W, C]
            fused = bev_attended.permute(0, 2, 1).view(B, C, H, W)
            return fused, queries_proj

        else:
            raise ValueError("fusion_type must be 'residual', 'concat' or 'cross-attention'")

# class CaptionBEVAdapter(nn.Module):
#     def __init__(self, query_dim, bev_channels, num_queries, H, W, fusion_type="residual"):
#         """
#         query_dim: Q-Former 输出维度
#         bev_channels: 原始 BEV 特征通道数
#         num_queries: Q-Former query 数
#         H, W: BEV 高宽
#         fusion_type: "residual", "concat", "cross-attention"
#         """
#         super().__init__()
#         self.fusion_type = fusion_type
#         self.H = H
#         self.W = W

#         # Adapter: 将 queries 映射到 BEV 通道
#         self.adapter = nn.Linear(query_dim, bev_channels)

#         if fusion_type == "concat":
#             # 如果使用 concat，需要一个 1x1 conv 降维
#             self.conv = nn.Conv2d(bev_channels*2, bev_channels, kernel_size=1)
#         elif fusion_type == "cross-attention":
#             # Multihead Attention
#             self.attn = nn.MultiheadAttention(embed_dim=bev_channels, num_heads=8, batch_first=True)

#     def forward(self, queries, bev_feature):
#         """
#         queries: [B, num_queries, query_dim]
#         bev_feature: [B, C, H, W]
#         """
#         B, C, H, W = bev_feature.shape

#         # 1. Adapter 投影
#         queries_proj = self.adapter(queries)  # [B, num_queries, C]
#         if self.fusion_type == "residual":
#             # 取平均，广播到 BEV
#             queries_global = queries_proj.mean(dim=1)             # [B, C]
#             queries_global = queries_global.unsqueeze(2).unsqueeze(3).expand(B, C, H, W)
#             fused = bev_feature + queries_global
#             return fused, queries_proj

#         elif self.fusion_type == "concat":
#             queries_global = queries_proj.mean(dim=1).unsqueeze(2).unsqueeze(3).expand(B, C, H, W)
#             fused = torch.cat([bev_feature, queries_global], dim=1)  # [B, 2C, H, W]
#             fused = self.conv(fused)
#             return fused, queries_proj

#         elif self.fusion_type == "cross-attention":
#             # BEV 展平 [B, H*W, C]
#             bev_flat = bev_feature.flatten(2).permute(0, 2, 1)  # [B, H*W, C]
#             bev_attended, _ = self.attn(bev_flat, queries_proj, queries_proj)  # [B, H*W, C]
#             fused = bev_attended.permute(0, 2, 1).view(B, C, H, W)
#             return fused, queries_proj

#         else:
#             raise ValueError("fusion_type must be 'residual', 'concat' or 'cross-attention'")
# # ------- 测试 -------
if __name__ == "__main__":
    # 假设 caption feature 来自 BERT/CLIP
    B, L, input_dim = 4, 91, 768  # batch=2, token=10, dim=768
    caption_feat = torch.randn(B, L, input_dim)

    model = QFormer(query_dim=256, num_queries=32, input_dim=input_dim, hidden_dim=256)
    queries_out = model(caption_feat)

    print("输入 caption feature shape:", caption_feat.shape)   # [2, 10, 768]
    print("输出 queries shape:", queries_out.shape)          # [2, 32, 256]
    bev_features = torch.rand(4,128,64,129)
    adapter = CaptionBEVAdapter(query_dim=256, bev_channels=128, num_queries= 32,H = 64, W = 129, fusion_type="residual")
    fused_bev = adapter(queries_out, bev_features)
    print(fused_bev.shape)

    # # 看前两个 query embedding
    # print("前两个 query 向量:")
    # print(queries_out[0, :2])