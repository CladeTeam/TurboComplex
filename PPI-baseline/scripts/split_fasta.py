import math

input_file = "./PPI-baseline/proteins.fasta"   # 改成你的文件名
n_parts = 10

# 读取所有序列
records = []
with open(input_file, "r") as f:
    current = []
    for line in f:
        if line.startswith(">"):
            if current:
                records.append("".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        records.append("".join(current))

total = len(records)
print("Total sequences:", total)

per_part = math.ceil(total / n_parts)

for i in range(n_parts):
    start = i * per_part
    end = start + per_part
    part_records = records[start:end]

    out_file = f"part_{i+1}.fasta"
    with open(out_file, "w") as f:
        f.writelines(part_records)

    print(f"Saved {out_file}: {len(part_records)} sequences")
