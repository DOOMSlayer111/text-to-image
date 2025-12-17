import json
import csv
import os
import shutil

input_tsv = "data/cc12m_clean.tsv"
images_src_dir = "images"   # 原始下载的图片
output_dir = "dataset"
output_images = os.path.join(output_dir, "images")
output_jsonl = os.path.join(output_dir, "metadata.jsonl")

os.makedirs(output_images, exist_ok=True)

count_exist = 0
count_missing = 0

with open(input_tsv, "r", encoding="utf-8") as f_in, \
     open(output_jsonl, "w", encoding="utf-8") as f_out:

    reader = csv.reader(f_in, delimiter="\t")
    for filename, caption in reader:
        src = os.path.join(images_src_dir, filename)
        dst = os.path.join(output_images, filename)

        # 图片不存在跳过
        if not os.path.exists(src):
            count_missing += 1
            continue

        # 复制或硬链接
        if not os.path.exists(dst):
            try:
                os.link(src, dst)
            except:
                shutil.copy(src, dst)

        # ❗ 关键地方：file_name 必须包含 images/ 子目录
        entry = {
            "file_name": f"images/{filename}",
            "text": caption
        }
        f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")

        count_exist += 1

print(f"有效图片: {count_exist}, 缺失图片: {count_missing}")
print(f"metadata.jsonl 已保存到 {output_jsonl}")
