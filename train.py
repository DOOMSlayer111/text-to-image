import os
import json
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from accelerate import Accelerator
from transformers import CLIPTokenizer, CLIPTextModel
from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler,
    StableDiffusionPipeline,
)
from PIL import Image
from tqdm.auto import tqdm
from sd_config import parse_args


# ======================================================
# 自定义 PyTorch Dataset
# ======================================================

class CC12MDataset(Dataset):
    def __init__(self, root_dir):
        self.root = root_dir
        self.image_dir = os.path.join(root_dir, "images")
        self.metadata_path = os.path.join(root_dir, "metadata.jsonl")

        # 读取 caption
        self.samples = []
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                self.samples.append(item)

        # 变换
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(256),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        entry = self.samples[idx]
        img_path = os.path.join(self.root, entry["file_name"])

        # 确保返回的是 PIL.Image，永远不会是 list
        image = Image.open(img_path).convert("RGB")

        return {
            "image": self.transform(image),
            "text": entry["text"]
        }


# ======================================================
# 主程序
# ======================================================

def main():
    args = parse_args()

    accelerator = Accelerator(
        mixed_precision=args.mixed_precision
    )

    # ==================================================
    # 加载数据集（不再使用 HuggingFace datasets）
    # ==================================================
    print("📁 Loading custom dataset from:", args.train_data_dir)

    dataset = CC12MDataset(args.train_data_dir)

    print("📌 Total samples:", len(dataset))

    # Tokenizer
    tokenizer = CLIPTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer"
    )

    # ==================================================
    # 整理功能
    # ==================================================
    def collate_fn(batch):
        pixel_values = torch.stack([item["image"] for item in batch])

        texts = [item["text"] for item in batch]
        input_ids = tokenizer(
            texts,
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).input_ids

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids
        }

    train_dataloader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        # # 新加的
        # num_workers=2,
        # pin_memory=False,
        # prefetch_factor=2
    )

    # ==================================================
    # 加载 Stable Diffusion 组件
    # ==================================================
    noise_scheduler = DDPMScheduler.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="scheduler",
    )

    text_encoder = CLIPTextModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="text_encoder"
    )

    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae"
    )

    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="unet"
    )

    # 冻结 VAE 和 text encoder
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.learning_rate)
    # 使用 channels_last 优化 UNet
    unet.to(memory_format=torch.channels_last)
    # 加速
    unet, optimizer, train_dataloader = accelerator.prepare(
        unet, optimizer, train_dataloader
    )

    vae.to(accelerator.device)
    text_encoder.to(accelerator.device)

    # ==================================================
    # 训练循环
    # ==================================================
    num_steps = len(train_dataloader) * args.num_train_epochs
    progress_bar = tqdm(range(num_steps), disable=not accelerator.is_local_main_process)

    for epoch in range(args.num_train_epochs):
        for batch in train_dataloader:

            with accelerator.accumulate(unet):

                latents = vae.encode(batch["pixel_values"]).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]

                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,),
                    device=latents.device
                ).long()

                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                encoder_hidden_states = text_encoder(
                    batch["input_ids"],
                    return_dict=False
                )[0]

                noise_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states
                ).sample

                loss = F.mse_loss(noise_pred, noise)

                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()

            progress_bar.update(1)
            progress_bar.set_postfix({"loss": loss.item()})

    accelerator.wait_for_everyone()

    # ==================================================
    # 保存模型
    # ==================================================
    if accelerator.is_main_process:
        pipeline = StableDiffusionPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            unet=accelerator.unwrap_model(unet),
            text_encoder=text_encoder,
            vae=vae
        )
        pipeline.save_pretrained(args.output_dir)
        print("🎉 Training complete!")


if __name__ == "__main__":
    main()
