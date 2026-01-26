import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration

# === 1. 加载预训练 BLIP-2 (Q-Former 已包含) ===
model_id = "Salesforce/blip2-opt-2.7b"  # 也可以用 blip2-flan-t5-xl
processor = Blip2Processor.from_pretrained(model_id)
model = Blip2ForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

# === 2. 输入数据（示例: 图像 + 文本提示） ===
from PIL import Image
import requests

url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/cats.png"
raw_image = Image.open(requests.get(url, stream=True).raw).convert("RGB")

inputs = processor(images=raw_image, text="a photo of", return_tensors="pt").to(device, torch.float16)

# === 3. 前向传播（使用 Q-Former + LLM）===
generated_ids = model.generate(**inputs, max_new_tokens=20)
generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("Generated caption:", generated_text)
