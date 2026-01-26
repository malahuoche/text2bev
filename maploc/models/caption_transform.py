from transformers import BlipProcessor, BlipForConditionalGeneration, BertModel, BertTokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import BertTokenizer, BertModel



from transformers import Blip2Processor, Blip2ForConditionalGeneration

import torch.nn as nn
import torch
import torch.nn as nn
class CaptionConfidence(nn.Module):
    """
    输入:
        z_cap: [B, D] (caption embedding)
    输出:
        alpha: [B, 1] ∈ (0,1)
    """

    def __init__(self, d_cap, hidden=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_cap, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z_cap):
        alpha = torch.sigmoid(self.mlp(z_cap))   # [B,1]
        return alpha

class BEVCaptionAlign(nn.Module):
    def __init__(self, bev_query_dim=768, caption_dim=768, hidden_dim=512):
        super().__init__()
        # 投影 BEV queries 到 caption embedding 空间
        self.proj_bev = nn.Sequential(
            nn.LayerNorm(bev_query_dim),
            nn.Linear(bev_query_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, caption_dim),
            nn.LayerNorm(caption_dim)
        )

    def forward(self, bev_queries,  pooled=True):
        """
        bev_queries: [B, Nq, bev_query_dim]
        caption_feat: [B, L, caption_dim] 或 [B, caption_dim]
        pooled: 是否对 caption 做平均池化
        """
        B, Nq, _ = bev_queries.size()

        # 投影 BEV queries
        bev_proj = self.proj_bev(bev_queries)  # [B, Nq, caption_dim]
        # print(bev_proj.shape)
        # pool caption
        # if caption_feat.dim() == 3 and pooled:
        #     caption_pooled = caption_feat.mean(dim=1)  # [B, caption_dim]
        # else:
        #     caption_pooled = caption_feat  # [B, caption_dim]

        # # 对齐 loss
        # bev_mean = bev_proj.mean(dim=1)  # [B, caption_dim]
        # loss = ((bev_mean - caption_pooled)**2).mean()
        return bev_proj
    
class MapToCaptionAlign(nn.Module):
    """
    将带有空间维度的 Map Embedding [B, C, H, W] 
    转换为与 Caption Embedding [B, D_cap] 对齐的特征向量。
    该特征可用于对比损失 L_Contrast。
    """
    def __init__(self, map_channels=9, caption_dim=768, hidden_dim=256):
        """
        Args:
            map_channels (int): Map Embedding 的通道数 C。
            caption_dim (int): 目标 Caption Embedding 的维度 D_cap (例如 768)。
            hidden_dim (int): MLP 隐藏层的维度。
        """
        super().__init__()

        # 投影头结构，用于将 C 维特征投影到 D_cap 维
        self.proj_map = nn.Sequential(
            # 1. LayerNorm: 作用于通道维度 C 之后，但在进行线性投影前。
            #    注意：这里我们假设 LayerNorm 作用于 GAP 后的向量 [B, C] 上。
            nn.LayerNorm(map_channels), 
            nn.Linear(map_channels, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, caption_dim),
            nn.LayerNorm(caption_dim)
        )

        # Global Average Pooling (GAP) 用于消除空间维度 H x W
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, map_embedding):
        """
        map_embedding: [B, C, H, W]
        Output: [B, D_cap]
        """
        B, C, H, W = map_embedding.size()

        # 1. 空间维度压缩 (Global Average Pooling)
        # 结果形状: [B, C, 1, 1]
        map_pooled = self.global_avg_pool(map_embedding)

        # 2. 移除冗余的 1x1 维度
        # 结果形状: [B, C]
        map_pooled = map_pooled.squeeze(3).squeeze(2)

        # 3. 特征投影 (MLP 转换)
        # 结果形状: [B, D_cap]
        map_proj = self.proj_map(map_pooled)

        return map_proj
class BEVCaptionFusion(nn.Module):
    def __init__(self, query_dim=768, caption_dim=768, bev_dim=128, bev_h=64, bev_w=129):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w

        # 融合 MLP (也可以换成 cross-attention)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(query_dim + caption_dim, bev_dim),
            nn.ReLU(),
            nn.Linear(bev_dim, bev_dim)
        )

        # 投影回 dense BEV grid
        self.project_back = nn.Linear(bev_dim, bev_h * bev_w * bev_dim)

    def forward(self, bev_queries, caption_feat):
        """
        bev_queries: [B, Nq, Cq]   # Q-Former 输出的 BEV queries
        caption_feat: [B, Cc]      # Caption embedding (LLM / encoder)
        """
        B, Nq, Cq = bev_queries.size()
        Cc = caption_feat.size(-1)

        # # 扩展 caption 维度，使其和 queries 对齐
        caption_expanded = caption_feat.unsqueeze(1).expand(B, Nq, Cc)  # [B, Nq, Cc]
        # print("bev_quires shape:", bev_queries.shape)
        # print("caption_feat shape:", caption_feat.shape)  
        # 拼接 BEV queries + caption feature
        fused = torch.cat([bev_queries, caption_expanded], dim=-1)  # [B, Nq, Cq+Cc]
        # print("bev_fused shape:", fused.shape) 
        # 融合
        fused = self.fusion_mlp(fused)  # [B, Nq, bev_dim]

        # Pooling 得到全局 BEV 语义向量
        fused_global = fused.mean(dim=1)  # [B, bev_dim]

        # 投影回 grid
        bev_grid = self.project_back(fused_global)  # [B, H*W*C]
        bev_grid = bev_grid.view(B, self.bev_h, self.bev_w, -1)  # [B, H, W, bev_dim]
        bev_grid = bev_grid.permute(0, 3, 1, 2).contiguous() 
        return bev_grid
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class CaptionFeatureExtractor(nn.Module):
    def __init__(self, pretrained_model_name="/home/classlab3/dc/depth/OrienterNet/maploc/bert-base-uncased"):
        super(CaptionFeatureExtractor, self).__init__()
        # 加载预训练的 BERT 模型，但让它可以继续训练
        self.tokenizer = BertTokenizer.from_pretrained(pretrained_model_name)
        self.bert = BertModel.from_pretrained(pretrained_model_name)
    
    def forward(self, captions):
        # 对 caption 进行编码
        inputs = self.tokenizer(captions, return_tensors="pt", padding=True, truncation=True).to(next(self.bert.parameters()).device)
        outputs = self.bert(**inputs)
        print(next(self.bert.parameters()).device)

        # 提取最后一层的输出，通常可以通过对所有 token 的特征进行平均来获得句子的特征表示
        pooled_output = outputs.last_hidden_state.mean(dim=1)
        return pooled_output


        # return outputs.last_hidden_state # torch.Size([4, 114, 768])


# tokenizer = BertTokenizer.from_pretrained('/home/yc57480/depth/OrienterNet/maploc/bert-base-uncased')
# model = BertModel.from_pretrained("/home/yc57480/depth/OrienterNet/maploc/bert-base-uncased")
# text = "Replace me by any text you'd like."
# encoded_input = tokenizer(text, return_tensors='pt')
# output = model(**encoded_input)
# H, W, C = 64, 129, 128
# text_features = output.last_hidden_state.mean(dim=1)
# # print("Loaded features:", text_features.shape)

# projection_text = nn.Linear(768, C)  # 768 -> 512
# text_projected = projection_text(text_features)
# # print("new features:", text_projected.shape)
# # 2. 广播文本特征到 H × W × C
# text_projected = text_projected.unsqueeze(2).unsqueeze(3)  # [1, C] -> [1, 1, C]
# text_projected = text_projected.expand(1,C,H, W)  # 广播到 [H, W, C]
# print("Broadcasted text features shape:", text_projected.shape)  # 应输出 torch.Size([64, 129, 128])

