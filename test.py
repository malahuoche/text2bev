# import torch
# from transformers import Blip2QFormerModel

# from transformers import Blip2QFormerModel

# # 只加载 Q-Former 预训练权重
# q_former = Blip2QFormerModel.from_pretrained(
#     "/home/yc57480/depth/OrienterNet/blip2-opt-2.7b").q_former



import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image
import requests

# 1. 加载完整 BLIP-2 模型
model = Blip2ForConditionalGeneration.from_pretrained(
    "/home/yc57480/depth/OrienterNet/blip2-opt-2.7b",
    torch_dtype=torch.float16,
    device_map="auto"
)

processor = Blip2Processor.from_pretrained("/home/yc57480/depth/OrienterNet/blip2-opt-2.7b", device="cuda")

# 2. 拿到 Q-Former 和 query_tokens
qformer = model.qformer                # Blip2QFormerModel
query_tokens = model.query_tokens      # 已预训练好的参数
print("query_tokens shape:", query_tokens.shape)  # [1, num_queries, hidden_size]#[1,32,768]
# hidden_size = qformer.config.hidden_size  #
hidden_size =  1408 #
print("feature shape:", hidden_size) #768


# 假设 BEV 特征
B, C_bev, H, W = 1, 128, 64, 129
bev_feat = torch.randn(B, C_bev, H, W, device="cpu", dtype=torch.float16)
bev_small = F.adaptive_avg_pool2d(bev_feat, (16, 32))  # 32*44=1408
B, C, H, W = bev_small.shape
bev_flat = bev_small.flatten(2).transpose(1, 2)  # [B, H*W, C] = [4, 1024, 128]
# 1. Flatten 空间维度
# bev_flat = bev_feat.flatten(2).transpose(1, 2)  # [B, H*W, C_bev]【4，8256，128】
print("bev_flat shape:", bev_flat.shape) 
# 2. Linear 投影到 hidden_size
# proj = nn.Linear(C_bev, hidden_size).cuda().half()
proj = nn.Linear(C_bev, hidden_size).half()
bev_encoded = proj(bev_flat)  # [B, H*W, hidden_size]【4，8256，768】

print("bev_encode shape:", bev_encoded.shape) 
# 3. batch 扩展 query tokens
query_embeds = query_tokens.expand(B, -1, -1)#【4，32，768】
print("bev_embed shape:", query_embeds.shape) 
# 4. 前向 Q-Former
with torch.no_grad():
    outputs = qformer(
        query_embeds=query_embeds,
        encoder_hidden_states=bev_encoded,
        encoder_attention_mask=None,
        return_dict=True
    )

queries_out = outputs.last_hidden_state  # [B, num_queries, hidden_size]
print("queries_out shape:", queries_out.shape)

# 读取图片
# image = Image.open("/home/yc57480/depth/OrienterNet/demo.jpg").convert("RGB")
# # 图像编码
# inputs = processor(images=image, return_tensors="pt").to("cpu", torch.float16)

# from transformers import Blip2VisionModel

# vision_model = model.vision_model  # 如果你是 Blip2ForConditionalGeneration
# vision_model.eval()

# with torch.no_grad():
#     image_feats = vision_model(inputs["pixel_values"].to("cpu", torch.float16)).last_hidden_state
#     # shape: [B, seq_len, hidden_dim]
# # 4. 前向：把 query_tokens 输入到 Q-Former
    
# with torch.no_grad():
#     query_embeds = query_tokens.expand(image_feats.size(0), -1, -1)  # [B, num_queries, C]
#     outputs = qformer(
#         query_embeds,
#         encoder_hidden_states=image_feats,  # 现在是视觉特征
#         encoder_attention_mask=None,s
#         return_dict=True,
#     )
# # 5. 得到最后的 query 特征
# queries_out = outputs.last_hidden_state   # [B, num_queries, hidden_size]
# print("queries_out:", queries_out.shape)
