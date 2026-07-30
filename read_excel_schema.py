import sys
import os
import json
from datetime import date, datetime
from typing import Any, Dict, List, Tuple
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter


def find_header_row(ws, max_scan_rows: int = 20) -> int:
    last_row = min(ws.max_row or 1, max_scan_rows)
    for r in range(1, last_row + 1):
        # values_only=True 返回的是元组(该行的各列值)，不能再访问 .value
        row_vals = next(ws.iter_rows(min_row=r, max_row=r, values_only=True))
        if any(v is not None and (not isinstance(v, str) or v.strip() != "") for v in row_vals):
            return r
    return 1

def build_unique_headers(headers: List[Any]) -> List[str]:
    result = []
    seen = {}
    for idx, v in enumerate(headers, start=1):
        name = str(v).strip() if v is not None and str(v).strip() != "" else f"Column{idx}"
        base = name
        k = 1
        while name in seen:
            k += 1
            name = f"{base}_{k}"
        seen[name] = True
        result.append(name)
    return result


def infer_type_from_samples(samples: List[Any]) -> str:
    non_nulls = [v for v in samples if v is not None and (not isinstance(v, str) or v.strip() != "")]
    if not non_nulls:
        return "empty"

    has_datetime = any(isinstance(v, (datetime, date)) for v in non_nulls)
    if has_datetime:
        return "date/datetime"
    if any(isinstance(v, bool) for v in non_nulls):
        if all(isinstance(v, bool) for v in non_nulls):
            return "bool"
        return "string/mixed"

    numerics = []
    others = []
    for v in non_nulls:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            numerics.append(v)
        else:
            if isinstance(v, str):
                sv = v.strip()
                try:
                    iv = int(sv)
                    numerics.append(iv)
                    continue
                except Exception:
                    pass
                try:
                    fv = float(sv)
                    numerics.append(fv)
                    continue
                except Exception:
                    pass
            others.append(v)

    if others and numerics:
        return "string/mixed"
    if others and not numerics:
        return "string/mixed"  

    has_float_fraction = any(isinstance(x, float) and (not float(x).is_integer()) for x in numerics)
    if has_float_fraction:
        return "float"
    if all(float(x).is_integer() for x in numerics):
        return "int"
    return "float"


def analyze_sheet(ws, sample_limit: int = 200) -> Dict[str, Any]:
    header_row = find_header_row(ws)
    max_col = ws.max_column or 0
    header_vals = [c for c in ws.iter_rows(min_row=header_row, max_row=header_row, max_col=max_col, values_only=True)][0] if max_col > 0 else []
    headers = build_unique_headers(header_vals)
    start_data_row = header_row + 1
    end_data_row = min(ws.max_row or start_data_row, start_data_row + sample_limit - 1)

    # 采样每列的值
    col_samples: List[List[Any]] = [[] for _ in range(max_col)]
    if max_col > 0 and start_data_row <= end_data_row:
        for row in ws.iter_rows(min_row=start_data_row, max_row=end_data_row, min_col=1, max_col=max_col, values_only=True):
            for ci, val in enumerate(row):
                col_samples[ci].append(val)

    # 生成列信息
    columns_info = []
    for idx in range(1, max_col + 1):
        letter = get_column_letter(idx)
        name = headers[idx - 1] if idx - 1 < len(headers) else f"Column{idx}"
        samples = col_samples[idx - 1] if idx - 1 < len(col_samples) else []
        inferred = infer_type_from_samples(samples)
        non_null_count = sum(1 for v in samples if v is not None and (not isinstance(v, str) or v.strip() != ""))

        columns_info.append({
            "index": idx,
            "letter": letter,
            "name": name,
            "inferred_type": inferred,
            "non_null_samples": non_null_count,
        })

    return {
        "name": ws.title,
        "dimensions": {"max_row": ws.max_row or 0, "max_column": max_col},
        "header_row": header_row,
        "columns": columns_info,
    }


def analyze_workbook(xlsx_path: str, sample_limit: int = 200) -> Dict[str, Any]:
    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    result = {
        "file": os.path.abspath(xlsx_path),
        "sheets": []
    }
    for ws in wb.worksheets:
        result["sheets"].append(analyze_sheet(ws, sample_limit=sample_limit))
    wb.close()
    return result


def print_schema(schema: Dict[str, Any]) -> None:
    print(f"文件: {schema.get('file')}")
    print(f"工作表数量: {len(schema.get('sheets', []))}")
    for s in schema.get("sheets", []):
        print(f"\n=== 工作表: {s['name']} ===")
        dims = s["dimensions"]
        print(f"尺寸: max_row={dims['max_row']}, max_column={dims['max_column']}")
        print(f"表头行: {s['header_row']}")
        print("列信息:")
        for c in s["columns"]:
            print(f"  - [{c['index']}] {c['letter']}: {c['name']} | 类型: {c['inferred_type']} | 非空样本: {c['non_null_samples']}")


def save_schema(schema: Dict[str, Any], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)


def main():
    xlsx_path = r"f:\python_train\math\附件.xlsx"
    sample_limit = 200
    if len(sys.argv) >= 2:
        xlsx_path = sys.argv[1]
    if len(sys.argv) >= 3:
        try:
            sample_limit = int(sys.argv[2])
        except Exception:
            pass

    if not os.path.exists(xlsx_path):
        print(f"文件不存在: {xlsx_path}")
        sys.exit(1)

    try:
        schema = analyze_workbook(xlsx_path, sample_limit=sample_limit)
        print_schema(schema)
        out_json = os.path.join(os.path.dirname(os.path.abspath(xlsx_path)), "schema.json")
        save_schema(schema, out_json)
        out_json_cn = os.path.join(os.path.dirname(os.path.abspath(xlsx_path)), "数据结构.json")
        save_schema(schema, out_json_cn)
        print(f"\n已保存结构到: {out_json}\n已保存中文结构到: {out_json_cn}")
    except Exception as e:
        print(f"分析失败: {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()