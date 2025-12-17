# utils/sd_config.py
import argparse
import os

def parse_args():
    parser = argparse.ArgumentParser(description="Stable Diffusion Training (CC12M Custom Dataset)")

    # pretrained sd model
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default="runwayml/stable-diffusion-v1-5",
    )

    # your dataset path
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default="dataset",
        help="必须包含 images/ 和 metadata.jsonl",
    )

    parser.add_argument("--image_column", type=str, default="image")
    parser.add_argument("--caption_column", type=str, default="text")

    # training settings
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--mixed_precision", type=str, default="fp16")
    parser.add_argument("--seed", type=int, default=42)

    # output
    parser.add_argument("--output_dir", type=str, default="sd_model_output")

    # logging
    parser.add_argument("--logging_dir", type=str, default="logs")

    args = parser.parse_args()
    return args
