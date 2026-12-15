import os
import pandas as pd
import orfipy_core
from Bio.Seq import Seq
from Bio import SeqIO

FASTA_EXTS = (".fasta", ".fa", ".faa", ".fna", ".ffn", ".fsa")
FASTA_DNA_EXTS = (".fna", ".ffn", ".fsa")

def normalize_output_files(output_files):
    if isinstance(output_files, (list, tuple)):
        return list(output_files)
    return [output_files]

def is_fasta_output(output_file):
    return output_file.lower().endswith(FASTA_EXTS)

def infer_fasta_seq_type(output_file, default="prot"):
    if output_file.lower().endswith(FASTA_DNA_EXTS):
        return "dna"
    return default

def sanitize_sheet_name(sheet_name):
    safe = []
    for ch in str(sheet_name):
        if ch.isascii() and (ch.isalnum() or ch in ("-", "_")):
            safe.append(ch)
        else:
            safe.append("_")
    return "".join(safe) or "sheet"

def normalize_fasta_id(record_id):
    return str(record_id).strip().replace(" ", "_")

def wrap_fasta_sequence(seq, width=60):
    return "\n".join(seq[i:i + width] for i in range(0, len(seq), width))

def write_orf_fasta(orf_records, output_file, seq_type="prot"):
    with open(output_file, "w") as handle:
        for rec in orf_records:
            seq = rec["prot"] if seq_type == "prot" else rec["dna"]
            if not seq:
                continue
            header = (
                f"{rec['id']}|orf={rec['orf_num']}|range={rec['range']}|strand={rec['strand']}"
            )
            handle.write(f">{header}\n")
            handle.write(wrap_fasta_sequence(seq) + "\n")

def extract_orfs(seq_str, max_orfs=20):
    try:
        found_orfs = orfipy_core.orfs(
            seq_str,
            minlen=60,
            starts=["ATG", "GTG", "TTG"],
            stops=["TAA", "TGA", "TAG"],
        )
    except Exception:
        found_orfs = []

    found_orfs.sort(key=lambda x: x[0])
    if max_orfs:
        found_orfs = found_orfs[:max_orfs]

    results = []
    for i, item in enumerate(found_orfs):
        start = item[0]
        end = item[1]
        strand = item[2]

        raw_dna = seq_str[start:end]
        if strand == "-":
            final_dna = str(Seq(raw_dna).reverse_complement())
        else:
            final_dna = raw_dna

        try:
            final_prot = str(Seq(final_dna).translate(to_stop=True))
        except Exception:
            final_prot = ""

        results.append(
            {
                "orf_num": i + 1,
                "start": start,
                "end": end,
                "strand": strand,
                "dna": final_dna,
                "prot": final_prot,
                "range": f"{start + 1}-{end}",
            }
        )
    return results

def get_record_id(row_data, fallback_index):
    for key in ("id", "ID", "name", "Name"):
        if key in row_data and pd.notna(row_data[key]):
            return normalize_fasta_id(row_data[key])
    return f"row_{fallback_index}"

def process_single_dataframe(df, sheet_name, max_orfs=20, collect_orfs=False):
    """
    处理单个 DataFrame 的逻辑函数
    """
    print(f"  -> 正在处理子表: '{sheet_name}' (共 {len(df)} 行)...")

    processed_rows = []
    orf_records = []

    for index, row in df.iterrows():
        row_data = row.to_dict()
        row_seq = len(processed_rows) + 1

        # 容错：确保 sequence 列存在且不为空
        if 'sequence' not in row or pd.isna(row['sequence']):
            processed_rows.append(row_data) # 原样放回
            continue

        seq_str = str(row['sequence']).upper()
        orfs = extract_orfs(seq_str, max_orfs)
        record_id = get_record_id(row_data, row_seq)

        for item in orfs:
            dna_with_sign = f"{item['strand']}{item['dna']}"
            prot_with_sign = f"{item['strand']}{item['prot']}"

            row_data[f"ORF{item['orf_num']}_Range"] = item["range"]
            row_data[f"ORF{item['orf_num']}_DNA"] = dna_with_sign
            row_data[f"ORF{item['orf_num']}_Prot"] = prot_with_sign

            if collect_orfs:
                orf_records.append(
                    {
                        "id": record_id,
                        "orf_num": item["orf_num"],
                        "range": item["range"],
                        "strand": item["strand"],
                        "dna": item["dna"],
                        "prot": item["prot"],
                    }
                )

        processed_rows.append(row_data)

    result_df = pd.DataFrame(processed_rows)
    if collect_orfs:
        return result_df, orf_records
    return result_df

def write_dataframe(df, output_file, sheet_name="Sheet1"):
    if output_file.lower().endswith(".xlsx"):
        with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    else:
        df.to_csv(output_file, index=False)

def write_outputs(df, orf_records, output_files, sheet_name="Sheet1", fasta_seq_type="prot"):
    for output_file in normalize_output_files(output_files):
        if output_file.lower().endswith(".xlsx"):
            write_dataframe(df, output_file, sheet_name=sheet_name)
        elif output_file.lower().endswith(".csv"):
            df.to_csv(output_file, index=False)
        elif is_fasta_output(output_file):
            seq_type = infer_fasta_seq_type(output_file, fasta_seq_type)
            write_orf_fasta(orf_records, output_file, seq_type=seq_type)
        else:
            df.to_csv(output_file, index=False)

def process_fasta_file(input_file, output_files, max_orfs=20, fasta_seq_type="prot"):
    print(f"开始读取 FASTA: {input_file}")
    records = []
    try:
        for record in SeqIO.parse(input_file, "fasta"):
            records.append({"id": record.id, "sequence": str(record.seq)})
    except Exception as e:
        print(f"读取 FASTA 失败: {e}")
        return

    if not records:
        print("FASTA 为空或无法解析。")
        return

    df = pd.DataFrame(records)
    result_df, orf_records = process_single_dataframe(
        df, "fasta", max_orfs, collect_orfs=True
    )
    write_outputs(
        result_df,
        orf_records,
        output_files,
        sheet_name="fasta",
        fasta_seq_type=fasta_seq_type,
    )
    print("FASTA 处理完成！")

def process_all_sheets(input_file, output_files, max_orfs=20, fasta_seq_type="prot"):
    print(f"开始读取文件: {input_file}")

    try:
        # sheet_name=None 会读取所有 sheet，返回一个字典 {sheet名: DataFrame}
        all_sheets = pd.read_excel(input_file, sheet_name=None)
    except Exception as e:
        print(f"读取 Excel 失败: {e}")
        return

    output_files_list = normalize_output_files(output_files)
    has_xlsx = any(f.lower().endswith(".xlsx") for f in output_files_list)
    needs_orfs = any(is_fasta_output(f) for f in output_files_list)

    writer = None
    if has_xlsx:
        writer = pd.ExcelWriter(
            next(f for f in output_files_list if f.lower().endswith(".xlsx")),
            engine="openpyxl",
        )

    for sheet_name, df in all_sheets.items():
        if needs_orfs:
            result_df, orf_records = process_single_dataframe(
                df, sheet_name, max_orfs, collect_orfs=True
            )
        else:
            result_df = process_single_dataframe(df, sheet_name, max_orfs)
            orf_records = []

        if writer:
            result_df.to_excel(writer, sheet_name=sheet_name, index=False)

        for output_file in output_files_list:
            if output_file.lower().endswith(".xlsx"):
                continue
            base, ext = os.path.splitext(output_file)
            safe_sheet = sanitize_sheet_name(sheet_name)
            sheet_output = f"{base}_{safe_sheet}{ext}"
            if output_file.lower().endswith(".csv"):
                result_df.to_csv(sheet_output, index=False)
            elif is_fasta_output(output_file):
                seq_type = infer_fasta_seq_type(output_file, fasta_seq_type)
                write_orf_fasta(orf_records, sheet_output, seq_type=seq_type)
            else:
                result_df.to_csv(sheet_output, index=False)

    if writer:
        writer.close()

    print("所有子表处理完成！")

if __name__ == "__main__":
    input_file = "all_ppi.fasta"
    output_files = [
        "orf_result_all_ppi.fasta",
        # "orf_result_all_ppi.xlsx",
        "orf_result_all_ppi.csv",
    ]
    if input_file.lower().endswith((".fasta", ".fa", ".fna")):
        process_fasta_file(input_file, output_files, max_orfs=20, fasta_seq_type="prot")
    else:
        process_all_sheets(input_file, output_files, max_orfs=20, fasta_seq_type="prot")
