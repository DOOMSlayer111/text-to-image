import os
import csv
import requests
import random
import threading
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


# ==============================
# 下载单张图片
# ==============================

def download_image(session, url, save_path, timeout=10):
    try:
        if os.path.exists(save_path):
            return True
        headers = {"User-Agent": "Mozilla/5.0"}
        with session.get(url, headers=headers, stream=True, timeout=timeout) as r:
            if r.status_code == 200 and "image" in r.headers.get("Content-Type", ""):
                with open(save_path, "wb") as f:
                    for chunk in r.iter_content(1024):
                        f.write(chunk)
                return True
    except Exception:
        pass
    return False


# ==============================
# 清洗函数
# ==============================

def clean_dataset(input_tsv, image_dir, output_tsv,
                  min_words=3, max_words=30):
    # 简单清洗：去除打不开的图、尺寸太小、caption 太短太长
    print("\n 开始清洗下载好的样本...")
    clean_count = 0
    total = 0

    with open(input_tsv, "r", encoding="utf-8") as f_in, \
            open(output_tsv, "w", encoding="utf-8", newline="") as f_out:

        writer = csv.writer(f_out, delimiter="\t")

        for line in f_in:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            filename, caption = parts
            total += 1

            # ---- caption 过滤 ----
            words = caption.split()
            if not (min_words <= len(words) <= max_words):
                continue

            # ---- 图片有效性 ----
            img_path = os.path.join(image_dir, filename)
            if not os.path.exists(img_path):
                continue
            try:
                im = Image.open(img_path)
                w, h = im.size
                im.close()
                if w < 64 or h < 64 or w / h > 3 or h / w > 3:
                    continue
            except (OSError, UnidentifiedImageError):
                continue

            # ---- 保留 ----
            writer.writerow([filename, caption])
            clean_count += 1

    print(f"✅ 清洗完成：共 {clean_count}/{total} 条有效样本")
    print(f"📁 结果保存为：{output_tsv}\n")


# ==============================
# 主函数：下载 + 清洗
# ==============================

def download_cc12m_subset(tsv_path="data/cc12m.tsv",
                          output_dir="images",
                          num_samples=20000,
                          threads=16,
                          resume=True):
    os.makedirs(output_dir, exist_ok=True)
    output_caption_path = os.path.join("data", "cc12m_subset.tsv")
    clean_output_path = os.path.join("data", "cc12m_clean.tsv")

    # === 读取 TSV 文件 ===
    with open(tsv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        data = list(reader)

    print(f"📖 数据集共 {len(data)} 条样本，准备下载 {num_samples} 条")

    # === 随机抽样 ===
    subset = random.sample(data, num_samples)

    # === 断点续传状态 ===
    downloaded = set()
    if resume and os.path.exists(output_caption_path):
        with open(output_caption_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if parts:
                    downloaded.add(parts[0])

    start_index = len(downloaded)
    print(f"⏩ 继续下载，从第 {start_index} 张开始")

    lock = threading.Lock()
    session = requests.Session()

    success_count = 0
    fail_count = 0

    with ThreadPoolExecutor(max_workers=threads) as executor, \
            open(output_caption_path, "a", encoding="utf-8") as out_f:

        futures = {}
        pbar = tqdm(total=num_samples, initial=start_index, desc="Downloading", unit="img")

        for i, (url, caption) in enumerate(subset):
            filename = f"{i + 1}.jpg"
            if filename in downloaded:
                continue
            save_path = os.path.join(output_dir, filename)
            futures[executor.submit(download_image, session, url, save_path)] = (filename, caption)

        for future in as_completed(futures):
            filename, caption = futures[future]
            ok = future.result()
            with lock:
                if ok:
                    success_count += 1
                    out_f.write(f"{filename}\t{caption}\n")
                    out_f.flush()
                else:
                    fail_count += 1
                pbar.update(1)
        pbar.close()

    print("\n=============================")
    print(f"成功下载: {success_count} 张")
    print(f"失败或跳过: {fail_count} 张")
    print(f"图片保存在: {os.path.abspath(output_dir)}")
    print(f"原始样本记录在: {output_caption_path}")
    print("=============================\n")

    clean_dataset(
        input_tsv=output_caption_path,
        image_dir=output_dir,
        output_tsv=clean_output_path
    )


if __name__ == "__main__":
    download_cc12m_subset(
        tsv_path="data/cc12m.tsv",
        output_dir="images",
        num_samples=5000,
        threads=32,
        resume=True
    )
