import re

input_file = "annot_time_log.txt"
output_file = "dedup.txt"

records = {}

with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        # 提取前缀
        prefix = line.split("_color_rgb_clip.png")[0]

        # 提取 time
        m = re.search(r"time:\s*([\d.]+)\s*s", line)
        if not m:
            continue
        time_val = float(m.group(1))

        # 只保留 time 最大的那一行
        if prefix not in records or time_val > records[prefix][0]:
            records[prefix] = (time_val, line)

with open(output_file, "w", encoding="utf-8") as f:
    for _, line in records.values():
        f.write(line)
