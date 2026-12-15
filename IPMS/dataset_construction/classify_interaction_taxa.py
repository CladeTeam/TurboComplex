import pandas as pd
import re
from io import StringIO

# ========= 0. 标记：方便你确认是不是新脚本 =========
print(">>> 运行的是 classify_interaction_taxa.py 的【新版本】脚本 <<<")

# ========= 1. 读取数据（彻底绕过 UnicodeDecodeError） =========
file_path = "./proteins_interaction.tsv"  # 如果不在同一目录，请写绝对路径

# 用二进制读取，再用 latin1 解码（不会报 UnicodeDecodeError）
with open(file_path, "rb") as f:
    raw_bytes = f.read()

text = raw_bytes.decode("latin1")  # latin1 对任何字节都能解码，不会抛错

# 用 StringIO 把字符串伪装成“文件”再给 pandas 读
df = pd.read_csv(StringIO(text), sep="\t", dtype=str)

print("数据读取完成。")
print(f"数据行数: {len(df)}, 列数: {len(df.columns)}")
print("前几列为：", list(df.columns[:10]))
print()

# ========= 2. 定义分类函数（噬菌体 / 大肠杆菌 / 其他 / 未知） =========
def classify_taxid(raw: str) -> str:
    """
    根据 Taxid 列的文本，将 interactor 分类为：
    - 'phage'   : 噬菌体
    - 'ecoli'   : 大肠杆菌
    - 'other'   : 其他物种
    - 'unknown' : 无法判断 / 缺失
    """
    if not isinstance(raw, str) or raw.strip() == "":
        return "unknown"

    text = raw.lower()

    # 是否是噬菌体
    is_phage = ("phage" in text) or ("bacteriophage" in text)

    # 是否是大肠杆菌（考虑多种写法）
    ecoli_patterns = [
        "escherichia coli",
        " e. coli",
        " e coli",
        "(ecoli)",
        " ecoli ",
        " ecoli(",
        "ecoli)"
    ]
    is_ecoli = any(p in text for p in ecoli_patterns) or re.search(r"\becoli\b", text) is not None

    if is_phage and is_ecoli:
        # 极少见：同一串同时出现噬菌体和大肠杆菌字样
        return "phage+ecoli"
    elif is_phage:
        return "phage"
    elif is_ecoli:
        return "ecoli"
    else:
        return "other"

# ========= 3. 对 A / B 两个 interactor 分类 =========
# 如果你的列名不同，请先 print(df.columns) 再改这两个变量
col_A = "Taxid interactor A"
col_B = "Taxid interactor B"

if col_A not in df.columns or col_B not in df.columns:
    print("列名不匹配！请先检查 df.columns，然后修改 col_A / col_B。")
    print("当前所有列：", list(df.columns))
    raise SystemExit

df["type_A"] = df[col_A].apply(classify_taxid)
df["type_B"] = df[col_B].apply(classify_taxid)

# ========= 4. 定义相互作用类型分类 =========
def classify_interaction(row) -> str:
    """
    根据 type_A 和 type_B 定义更细的相互作用类型。
    主要关心：
        - phage-phage
        - phage-ecoli
        - ecoli-ecoli
    同时给出其他组合：
        - phage-other
        - ecoli-other
        - other-other
        - contains-unknown   (含 unknown)
        - mixed-phage-ecoli  (A/B 中出现 phage+ecoli 这种混合情况)
    """
    tA = row["type_A"]
    tB = row["type_B"]

    # 先处理 unknown / 混合情况
    if tA == "phage+ecoli" or tB == "phage+ecoli":
        return "mixed-phage-ecoli"
    if tA == "unknown" or tB == "unknown":
        return "contains-unknown"

    # 重点关心的三类
    if tA == "phage" and tB == "phage":
        return "phage-phage"
    if (tA == "phage" and tB == "ecoli") or (tA == "ecoli" and tB == "phage"):
        return "phage-ecoli"
    if tA == "ecoli" and tB == "ecoli":
        return "ecoli-ecoli"

    # 其他组合，做更细一点区分
    if tA == "phage" or tB == "phage":
        return "phage-other"
    if tA == "ecoli" or tB == "ecoli":
        return "ecoli-other"

    # 剩下的是其他物种之间的相互作用
    return "other-other"

df["interaction_type"] = df.apply(classify_interaction, axis=1)

# ========= 5. 全局统计 =========
total = len(df)
print("========== 全部数据总体统计 ==========")
print(f"总记录数: {total}\n")

print("各类相互作用类型计数与比例：")
type_counts = df["interaction_type"].value_counts().sort_index()

for interaction_type, count in type_counts.items():
    percent = count / total * 100 if total > 0 else 0
    print(f"- {interaction_type:16s}: {count:6d} 条 ({percent:6.2f}%)")

print("\n========== A / B 物种类型分布（交叉表） ==========")
crosstab = pd.crosstab(df["type_A"], df["type_B"])
print(crosstab)

# ========= 6. 按你关心的三类做过滤 =========
phage_phage_df = df[df["interaction_type"] == "phage-phage"]
phage_ecoli_df = df[df["interaction_type"] == "phage-ecoli"]
ecoli_ecoli_df = df[df["interaction_type"] == "ecoli-ecoli"]

print("\n========== 三类重点相互作用的数量 ==========")
print(f"噬菌体-噬菌体 (phage-phage): {len(phage_phage_df)}")
print(f"噬菌体-大肠杆菌 (phage-ecoli): {len(phage_ecoli_df)}")
print(f"大肠杆菌-大肠杆菌 (ecoli-ecoli): {len(ecoli_ecoli_df)}")


# ========= 6b. 含有 other 的相互作用 =========
# 三类：phage-other、ecoli-other、other-other

phage_other_df = df[df["interaction_type"] == "phage-other"]
ecoli_other_df = df[df["interaction_type"] == "ecoli-other"]
other_other_df = df[df["interaction_type"] == "other-other"]

print("\n========== 含有 other 的相互作用统计 ==========")
print(f"phage-other   : {len(phage_other_df)}")
print(f"ecoli-other   : {len(ecoli_other_df)}")
print(f"other-other   : {len(other_other_df)}")

# 汇总一个总表：所有涉及 other 的相互作用
has_other_mask = df["interaction_type"].isin(["phage-other", "ecoli-other", "other-other"])
other_all_df = df[has_other_mask]
print(f"\n含有 other 的相互作用总数: {len(other_all_df)}")


# ========= 7. 打印每一类的前几行示例 =========
def print_example(df_sub, name, n=5):
    print(f"\n===== {name} 示例（前 {n} 条）=====")
    if len(df_sub) == 0:
        print("无记录")
    else:
        print(df_sub.head(n)[[col_A, "type_A", col_B, "type_B", "interaction_type"]])

print_example(phage_phage_df, "噬菌体-噬菌体")
print_example(phage_ecoli_df, "噬菌体-大肠杆菌")
print_example(ecoli_ecoli_df, "大肠杆菌-大肠杆菌")

# ========= 8. 可选：将三类结果分别导出为 TSV 文件 =========
save_results = True  # 如果不想保存文件，可以改为 False

if save_results:
    phage_phage_df.to_csv("interaction_phage_phage.tsv", sep="\t", index=False)
    phage_ecoli_df.to_csv("interaction_phage_ecoli.tsv", sep="\t", index=False)
    ecoli_ecoli_df.to_csv("interaction_ecoli_ecoli.tsv", sep="\t", index=False)

    # 新增：保存包含 other 的几类
    phage_other_df.to_csv("interaction_phage_other.tsv", sep="\t", index=False)
    ecoli_other_df.to_csv("interaction_ecoli_other.tsv", sep="\t", index=False)
    other_other_df.to_csv("interaction_other_other.tsv", sep="\t", index=False)
    other_all_df.to_csv("interaction_with_other_all.tsv", sep="\t", index=False)

    print("\n已导出文件：")
    print(" - interaction_phage_phage.tsv")
    print(" - interaction_phage_ecoli.tsv")
    print(" - interaction_ecoli_ecoli.tsv")
    print(" - interaction_phage_other.tsv")
    print(" - interaction_ecoli_other.tsv")
    print(" - interaction_other_other.tsv")
    print(" - interaction_with_other_all.tsv")
