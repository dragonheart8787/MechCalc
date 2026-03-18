"""
報告匯出服務

支援格式：txt、csv
"""

import csv
import os
from datetime import datetime

import config


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def export_txt(title: str, content: str, filename: str | None = None) -> str:
    """將分析結果匯出為 txt 文字報告，回傳檔案路徑。"""
    if filename is None:
        filename = f"report_{_timestamp()}.txt"
    path = os.path.join(config.REPORT_OUTPUT_DIR, filename)

    header = (
        f"MechCalc 分析報告\n"
        f"產生時間：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"分析類型：{title}\n"
        f"{'=' * 50}\n\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        f.write(content)
        f.write(f"\n\n{'=' * 50}\n")
        f.write("此報告由 MechCalc 自動產生\n")

    return path


def export_csv(title: str, data: dict[str, float | str], filename: str | None = None) -> str:
    """將分析結果匯出為 csv，回傳檔案路徑。"""
    if filename is None:
        filename = f"report_{_timestamp()}.csv"
    path = os.path.join(config.REPORT_OUTPUT_DIR, filename)

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["MechCalc 分析報告"])
        writer.writerow(["產生時間", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
        writer.writerow(["分析類型", title])
        writer.writerow([])
        writer.writerow(["項目", "數值"])
        for k, v in data.items():
            writer.writerow([k, v])

    return path


def result_to_dict(formatted_text: str) -> dict[str, str]:
    """
    將格式化的結果文字（含 ：分隔的行）解析成 dict，
    方便匯出 csv。
    """
    out: dict[str, str] = {}
    for line in formatted_text.splitlines():
        line = line.strip()
        if "：" in line:
            key, _, val = line.partition("：")
            key = key.strip()
            val = val.strip()
            if key:
                out[key] = val
    return out
