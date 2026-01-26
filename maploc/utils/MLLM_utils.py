# run_inference.py
from PIL import Image
import os
from transformers import MllamaForConditionalGeneration, AutoProcessor, Qwen2VLForConditionalGeneration, AutoTokenizer
from qwen_vl_utils import process_vision_info
import torch
def getMessage(prompt, image=None, args=None):
    # if "llama" in args.model_path:
    #     message = [
    #         {"role": "user", "content": [
    #             {"type": "image"},
    #             {"type": "text", "text": prompt}
    #         ]}
    # #     ]
    # elif "qwen" in args.model_path:
    message = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt}
        ]}
    ]   
    return message

def vlm_inference(text=None, images=None, sys_message=None, processor=None, model=None, tokenizer=None, args=None):
        # if  "llama" in args.model_path:
        #     image = Image.open(images).convert('RGB')
        #     message = getMessage(text, args=args)
        #     input_text = processor.apply_chat_template(message, add_generation_prompt=True)
        #     inputs = processor(
        #         image,
        #         input_text,
        #         add_special_tokens=False,
        #         return_tensors="pt"
        #     ).to(model.device)

        #     output = model.generate(**inputs, max_new_tokens=2048)

        #     output_text = processor.decode(output[0])

        #     if "llama" in args.model_path:
        #         output_text = re.findall(r'<\|start_header_id\|>assistant<\|end_header_id\|>(.*?)<\|eot_id\|>', output_text, re.DOTALL)[0].strip()
        #     return output_text
        
        # elif "qwen" in args.model_path:
        message = getMessage(text, image=images, args=args)
        text = processor.apply_chat_template(
            message, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(message)
        with torch.no_grad():
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(model.device)
        generated_ids = model.generate(**inputs, max_new_tokens=256)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return output_text[0]

        # elif "llava" in args.model_path:
        #     conv_mode = "mistral_instruct"
        #     image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        #     if IMAGE_PLACEHOLDER in text:
        #         if model.config.mm_use_im_start_end:
        #             text = re.sub(IMAGE_PLACEHOLDER, image_token_se, text)
        #         else:
        #             text = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, text)
        #     else:
        #         if model.config.mm_use_im_start_end:
        #             text = image_token_se + "\n" + text
        #         else:
        #             text = DEFAULT_IMAGE_TOKEN + "\n" + text

        #     conv = conv_templates[conv_mode].copy()
        #     conv.append_message(conv.roles[0], text)
        #     conv.append_message(conv.roles[1], None)
        #     prompt = conv.get_prompt()

        #     input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        #     image = Image.open(images).convert('RGB')

        #     image_tensor = process_images([image], processor, model.config)[0]

        #     with torch.inference_mode():
        #         output_ids = model.generate(
        #             input_ids,
        #             images=image_tensor.unsqueeze(0).half().cuda(),
        #             image_sizes=[image.size],
        #             do_sample=True,
        #             temperature=0.2,
        #             top_p=None,
        #             num_beams=1,
        #             max_new_tokens=2048,
        #             use_cache=True,
        #             pad_token_id = tokenizer.eos_token_id,
        #         )

        #     outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        #     return outputs
                    
        # elif "gpt" in args.model_path:
        #     PROMPT_MESSAGES = [
        #         {
        #             "role": "user",
        #             "content": [
        #                 *map(lambda x: {"image": x, "resize": 768}, images),
        #                 text,
        #             ],
        #         },
        #     ]
        #     if sys_message is not None:
        #         sys_message_dict = {
        #             "role": "system",
        #             "content": sys_message
        #         }
        #         PROMPT_MESSAGES.append(sys_message_dict)
        #     params = {
        #         "model": "gpt-4o-2024-11-20",
        #         "messages": PROMPT_MESSAGES,
        #         "max_tokens": 400,
        #     }

        #     result = client.chat.completions.create(**params)

        #     return result.choices[0].message.content

def SceneDescription(obs_images, processor=None, model=None, tokenizer=None, args=None):
    # prompt = f"""You are a autonomous driving labeller. You have access to these front-view camera images of a car taken at a 0.5 second interval over the past 5 seconds. 
    # Imagine you are driving the car. 
    # Describe the driving scene according to traffic lights, movements of other cars or pedestrians and lane markings."""
    prompt = f""" you are a autonomous driving labeller. You have access to a front-view camera image of a car. Imagine you are driving the car. Your task is to describe only the following elements and their approximate positions (e.g., "on the left," "to the right," "in the distance"):
    1. **Buildings**  
    - building,parking,playground,grass,park,fores,water
    - Indicate the type of spot and its location.

    2. **Spots**  
    - tree, corssing, traffic signal, bus stop, lamp
    - Indicate the type of spot and its location .

    3. **Ways**  
    - hedge, fences, walls, kerb, cycleway, path, road, busway, tree row.
    - Provide basic details such as the number of lanes, the presence of a sidewalk, or the general direction if visible.

    **Important**:  
    - Do **not** include weather, vehicles, pedestrians, or other elements not listed above.  
    - Only include a section (Buildings, Spots, Ways) if there are corresponding elements present in the image.  
    - Do **not** describe buildings in detail; only mention their type and position.  
    - Provide only a concise note on each element’s relative position without extra detail or speculation.  
    - Use a list of bullet points for clarity.

    Please respond strictly according to these instructions.
    """

    result = vlm_inference(text=prompt, images=obs_images, processor=processor, model=model, tokenizer=tokenizer, args=args)
    return result

def DescribeObjects(obs_images, processor=None, model=None, tokenizer=None, args=None):

    prompt = f"""You are a autonomous driving labeller. You have access to a front-view camera images of a vehicle taken at a 0.5 second interval over the past 5 seconds. Imagine you are driving the car. What other road users should you pay attention to in the driving scene? List two or three of them, specifying its location within the image of the driving scene and provide a short description of the that road user on what it is doing, and why it is important to you."""

    result = vlm_inference(text=prompt, images=obs_images, processor=processor, model=model, tokenizer=tokenizer, args=args)

    return result


def read_image_paths(txt_file_path):
    """
    从文本文件中读取图像路径。

    Args:
        txt_file_path (str): 文本文件的路径，每行一个图像路径。

    Returns:
        list: 图像路径的列表。
    """
    if not os.path.isfile(txt_file_path):
        raise FileNotFoundError(f"Text file not found: {txt_file_path}")
    
    with open(txt_file_path, 'r', encoding='utf-8') as file:
        lines = file.readlines()
    
    # 去除每行的换行符和多余空格
    image_paths = [line.strip() for line in lines if line.strip()]
    return image_paths

# def caption_infer(image):
#       model = Qwen2VLForConditionalGeneration.from_pretrained("/home/dongcan/OpenEMMA-main/Qwen2-VL-7B-Instruct", torch_dtype=torch.bfloat16, device_map="auto")
#       processor = AutoProcessor.from_pretrained("/home/dongcan/OpenEMMA-main/Qwen2-VL-7B-Instruct")
#         tokenizer=None



# def main():
#     # 1. 初始化接口
    
#     model = Qwen2VLForConditionalGeneration.from_pretrained("/home/dongcan/OpenEMMA-main/Qwen2-VL-7B-Instruct", torch_dtype=torch.bfloat16, device_map="auto")
#     processor = AutoProcessor.from_pretrained("/home/dongcan/OpenEMMA-main/Qwen2-VL-7B-Instruct")
#     tokenizer=None
    
#     # 2. 加载观测图像
#     # 假设图像存储在 "images/" 目录下，命名为 "image1.jpg", "image2.jpg", ..., "image10.jpg"
#     # 2. 从文本文件中读取图像路径
#     # txt_file_path = "/data2/dc/boreas./image_paths.txt"  # 替换为你的实际文本文件路径
#     # try:
#     #     obs_images = read_image_paths(txt_file_path)
#     # except FileNotFoundError as e:
#     #     print(e)
#     #     return
#     # except Exception as e:
#     #     print(f"An error occurred while reading the image paths: {e}")
#     #     return

#     # 确保图像存在
#     # for img_path in obs_images:
#     #     if not os.path.isfile(img_path):
#     #         raise FileNotFoundError(f"Image file not found: {img_path}")
    
#     # 4. 调用推理函数
    
#     obs_images = "/data2/dc/boreas./boreas-2021-01-15-12-17/camera_512/1610731147204115.png"
#     # 场景描述
#     scene_description = SceneDescription(obs_images, processor, model, tokenizer)
#     print(f'Scene Description: {scene_description}')
    
#     # 物体描述
#     object_description = DescribeObjects(obs_images, processor, model, tokenizer)
#     print(f'Object Description: {object_description}')

    
        

# if __name__ == "__main__":
#     main()
