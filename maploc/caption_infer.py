from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

# 加载预训练模型和处理器
processor = BlipProcessor.from_pretrained("/home/classlab3/dc/depth/OrienterNet/maploc/Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("/home/classlab3/dc/depth/OrienterNet/maploc/Salesforce/blip-image-captioning-base").to("cuda")

# 加载图像
image = Image.open("/data2/dc/boreas./boreas-2021-01-15-12-17/camera_512/1610731064202405.png")

# 处理图像并生成输入特征
inputs = processor(image, return_tensors="pt").to("cuda")

# 生成图像描述
out = model.generate(**inputs)
caption = processor.decode(out[0], skip_special_tokens=True)

print(caption)
