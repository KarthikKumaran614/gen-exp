"""
Ex. No: 8
Image Generation Application Using Diffusion Models

AIM: To implement an image generation application using a pre-trained
Diffusion Model (Stable Diffusion) that synthesises images from text prompts.

Requirements:
    pip install diffusers transformers torch accelerate
    (GPU-enabled environment recommended, e.g. Google Colab with GPU runtime)
"""

from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
)
pipe = pipe.to("cuda")

prompt = "A futuristic city skyline at sunset, digital art, highly detailed"

image = pipe(
    prompt,
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]

image.save("generated_city.png")
print("Image generated and saved as generated_city.png")
