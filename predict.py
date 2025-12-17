# utils/predict.py
from diffusers import StableDiffusionPipeline
import torch

model_path = "sd_model_output"   # 训练保存的目录
prompt = "a building under the blue sky"
# prompt = "a beautiful cat sitting on the table"

pipe = StableDiffusionPipeline.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    safety_checker=None
).to("cuda")

image = pipe(prompt, num_inference_steps=30).images[0]
image.save("result.png")
print("生成完成：result.png")
