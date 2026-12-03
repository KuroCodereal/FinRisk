"""
BƯỚC 1 - Bộ dữ liệu sạch 2020-2025 và 9 chỉ tiêu tài chính.

    python du_lieu.py

Nguồn số liệu, chọn riêng cho từng năm:
  1. File Excel  YYYY-Vietnam.xlsx  trong DATA_DIR (đủ HOSE/HNX/UPCoM, có ngành ICB)  -> ưu tiên.
  2. Thư viện vnfinancialdata (BCTC hợp nhất, chỉ HOSE/HNX) cho năm nào không có file Excel.
Ngành ICB lấy từ file Excel (nếu có), rồi nganh_icb.csv, rồi MANUAL_ICB2.

9 chỉ tiêu: SIZE; thanh khoản CR, CASH; đòn bẩy DR; sinh lời ROA, OPM; trả lãi ICR;
dòng tiền CFO_TL (Beaver 1966; Casey & Bartczak 1985); hiệu quả tài sản ATO (Altman 1968).
Nhãn Risk của năm t = năm t+1 có >= RISK_MIN_FLAGS trong 3 dấu hiệu
(vốn chủ sở hữu âm, lỗ sau thuế, dòng tiền kinh doanh âm).

Kết quả (thư mục OUT_DIR): panel.csv, bao_cao_lam_sach.csv, kiem_tra_song_sot.csv
Cài đặt cho cả 3 file:
    pip install vnfinancialdata openpyxl scikit-learn xgboost matplotlib streamlit plotly
"""
import json
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ----------------------------- CẤU HÌNH -------------------------------------
DATA_DIR = "."                      # thư mục chứa 2020-Vietnam.xlsx ... (nếu có)
OUT_DIR = "outputs"
YEARS = list(range(2020, 2026))     # 2020-2025
INDUSTRY_FILE = "nganh_icb.csv"     # ticker, company, icb2
EXCLUDE_ICB2 = ["Ngân hàng", "Dịch vụ tài chính", "Bảo hiểm"]   # giữ Bất động sản
RISK_MIN_FLAGS = 2                  # rủi ro nếu có từ 2/3 dấu hiệu
# "auto": nếu có năm lấy từ thư viện (chỉ HOSE/HNX) thì giữ HOSE/HNX cho MỌI năm để mẫu đồng nhất
# "all" : giữ mọi sàn có trong dữ liệu      "hose_hnx": luôn chỉ giữ HOSE/HNX
SAMPLE = "auto"
MANUAL_ICB2 = {   # mã không có ngành trong nguồn nào (sửa nếu bạn phân loại khác)
    "EGL": "Hàng & Dịch vụ Công nghiệp",      # Urenco Gia Lâm
    "WTB": "Điện, nước & xăng dầu khí đốt",   # Thủy điện To Buông
    "XDC": "Xây dựng và Vật liệu",            # XD Công trình Tân Cảng
    "BCG": "Dịch vụ tài chính",               # 3 mã HOSE/HNX vắng mặt trong mẫu phi tài chính cũ
    "OGC": "Dịch vụ tài chính",
    "TVC": "Dịch vụ tài chính",
}
# ----------------------------------------------------------------------------

FEATURES = ["SIZE", "CR", "DR", "ROA", "OPM", "ICR", "CFO_TL", "ATO", "CASH"]
MONEY = ["current_assets", "cash", "total_assets", "total_liabilities", "current_liabilities", "equity",
         "revenue", "interest_expense", "operating_profit", "net_income", "cfo"]

# tên cột trong file Excel (dòng đầu tiêu đề)
EXCEL_COLS = {
    "current_assets": "CĐKT. TÀI SẢN NGẮN HẠN",
    "cash": "CĐKT. Tiền và tương đương tiền",
    "total_assets": "CĐKT. TỔNG CỘNG TÀI SẢN",
    "total_liabilities": "CĐKT. NỢ PHẢI TRẢ",
    "current_liabilities": "CĐKT. Nợ ngắn hạn",
    "equity": "CĐKT. VỐN CHỦ SỞ HỮU",
    "revenue": "KQKD. Doanh thu thuần",
    "interest_expense": "KQKD. Trong đó: Chi phí lãi vay",
    "operating_profit": "KQKD. Lợi nhuận thuần từ hoạt động kinh doanh",
    "net_income": "KQKD. Lợi nhuận sau thuế thu nhập doanh nghiệp",
    "cfo": "LCTT. Lưu chuyển tiền tệ ròng từ các hoạt động sản xuất kinh doanh (TT)",
}
# tên chỉ tiêu trong thư viện vnfinancialdata (cùng ý nghĩa)
LIB_ITEMS = {
    "current_assets": ("balance_sheet", "TÀI SẢN NGẮN HẠN"),
    "cash": ("balance_sheet", "Tiền và tương đương tiền"),
    "total_assets": ("balance_sheet", "TỔNG TÀI SẢN"),
    "total_liabilities": ("balance_sheet", "NỢ PHẢI TRẢ"),
    "current_liabilities": ("balance_sheet", "Nợ ngắn hạn"),
    "equity": ("balance_sheet", "VỐN CHỦ SỞ HỮU"),
    "revenue": ("income_statement", "Doanh số thuần"),
    "interest_expense": ("income_statement", "Trong đó: Chi phí lãi vay"),
    "operating_profit": ("income_statement", "Lãi/(lỗ) từ hoạt động kinh doanh"),
    "net_income": ("income_statement", "Lãi/(lỗ) thuần sau thuế"),
    "cfo": ("cash_flow", "Lưu chuyển tiền thuần từ các hoạt động sản xuất kinh doanh"),
}


def _norm(s):
    return " ".join(str(s).split("\n")[0].split())


# ------------------------------ ĐỌC DỮ LIỆU ---------------------------------
def read_excel_year(path, year):
    df = pd.read_excel(path)
    heads = {_norm(c): c for c in df.columns}
    out = pd.DataFrame({
        "ticker": df["Mã"].astype(str).str.strip(),
        "company": df["Tên công ty"],
        "exchange": df["Sàn"],
        "icb1": df["Ngành ICB - cấp 1"],
        "icb2": df["Ngành ICB - cấp 2"],
        "year": year,
    })
    # Đơn vị trên tiêu đề không đáng tin (2020-2022 ghi "Triệu" nhưng là "Đồng") -> suy theo độ lớn
    ta = heads[_norm(EXCEL_COLS["total_assets"])]
    med = pd.to_numeric(df[ta], errors="coerce").median()
    unit = "Tỷ" if med < 1e4 else ("Triệu" if med < 1e8 else "Đồng")
    factor = {"Tỷ": 1.0, "Triệu": 1e-3, "Đồng": 1e-9}[unit]
    for key, title in EXCEL_COLS.items():
        if _norm(title) not in heads:
            raise KeyError(f"{year}: không thấy cột {title!r} trong {path}")
        out[key] = pd.to_numeric(df[heads[_norm(title)]], errors="coerce") * factor
    out["source"] = "Excel"
    print(f"  {year}: Excel {len(out):>5} dòng | đơn vị {unit} -> tỷ VND")
    return out


def read_library(years):
    """BCTC hợp nhất HOSE/HNX từ vnfinancialdata, đơn vị đồng -> tỷ VND."""
    import vnfinancialdata as vnf
    cols, has_revenue = [], set()
    for statement in ("balance_sheet", "income_statement", "cash_flow"):
        raw = pd.concat([vnf.load(exchange=ex, statement=statement, start_year=min(years), end_year=max(years))
                         for ex in ("HSX", "HNX")], ignore_index=True)
        for key, (st, name) in LIB_ITEMS.items():
            if st != statement:
                continue
            codes = raw.loc[raw.item_name.eq(name), "item_code"].unique()
            if len(codes) != 1:
                raise ValueError(f"vnfinancialdata: {name!r} có {len(codes)} item_code")
            sub = raw[raw.item_code.eq(codes[0])].drop_duplicates(["ticker", "year"])
            if key == "revenue":
                has_revenue = set(sub.ticker)
            cols.append(sub.set_index(["ticker", "year", "exchange"]).value.rename(key) * 1e-9)
    p = pd.concat(cols, axis=1).reset_index()
    p = p[p.year.isin(years)].copy()
    p["exchange"] = p.exchange.map({"HSX": "HOSE", "HNX": "HNX"})
    # ngân hàng / chứng khoán / bảo hiểm dùng mẫu BCTC riêng, không có "Doanh số thuần"
    p["fin_template"] = ~p.ticker.isin(has_revenue)
    p["source"] = f"vnfinancialdata {vnf.__version__}"
    for y, n in p.groupby("year").size().items():
        print(f"  {y}: vnfinancialdata {n:>5} dòng (HOSE/HNX, hợp nhất) -> tỷ VND")
    return p


def industry_map(excel_frames):
    """ticker -> company, icb1, icb2: Excel mới nhất > nganh_icb.csv."""
    parts = []
    if excel_frames:
        e = pd.concat(excel_frames).sort_values("year")
        e = e[e.icb2.notna()].groupby("ticker")[["company", "icb1", "icb2"]].last()
        parts.append(e)
    if os.path.exists(INDUSTRY_FILE):
        f = pd.read_csv(INDUSTRY_FILE, encoding="utf-8-sig").set_index("ticker")
        f["icb1"] = f.get("icb1", np.nan)
        parts.append(f[["company", "icb1", "icb2"]])
    if not parts:
        return pd.DataFrame(columns=["company", "icb1", "icb2"])
    m = parts[0]
    for x in parts[1:]:
        m = m.combine_first(x)
    return m


def load_raw():
    files = {y: os.path.join(DATA_DIR, f"{y}-Vietnam.xlsx") for y in YEARS}
    excel_years = [y for y, f in files.items() if os.path.exists(f)]
    lib_years = [y for y in YEARS if y not in excel_years]
    print("Nguồn:", {"Excel": excel_years, "vnfinancialdata": lib_years})
    frames = [read_excel_year(files[y], y) for y in excel_years]
    if lib_years:
        lib = read_library(lib_years)
        m = industry_map(frames)
        lib = lib.join(m, on="ticker")
        lib["company"] = lib.company.fillna(lib.ticker)
        lib.loc[lib.fin_template & lib.icb2.isna(), "icb2"] = "Dịch vụ tài chính"
        frames.append(lib.drop(columns="fin_template"))
    return pd.concat(frames, ignore_index=True), lib_years


# ------------------------------ LÀM SẠCH ------------------------------------
def clean_panel(p):
    log = [("1. Dòng đọc vào (mọi ngành, mọi năm)", len(p))]
    p = p.drop_duplicates(["ticker", "year"]).sort_values(["ticker", "year"]).copy()
    log.append(("2. Sau khi bỏ dòng trùng mã-năm", len(p)))
    n_change = int((p.dropna(subset=["icb2"]).groupby("ticker")["icb2"].nunique() > 1).sum())
    for c in ["company", "icb1", "icb2"]:            # mỗi mã một ngành = phân loại mới nhất
        p[c] = p.groupby("ticker")[c].transform("last")
    log.append(("2b. Mã đổi ngành giữa các năm (dùng ngành mới nhất)", n_change))
    miss = p["icb2"].isna()
    p.loc[miss, "icb2"] = p.loc[miss, "ticker"].map(MANUAL_ICB2)
    p["icb2"] = p["icb2"].fillna("Chưa phân ngành")
    log.append(("3. Dòng chưa có ngành (giữ lại, ghi 'Chưa phân ngành')", int((p.icb2 == "Chưa phân ngành").sum())))
    p = p[~p["icb2"].isin(EXCLUDE_ICB2)].copy()
    log.append(("4. Sau khi loại ngân hàng / dịch vụ tài chính / bảo hiểm", len(p)))
    bad = p["total_assets"] <= 0                     # giá trị vô lý -> thiếu, không gán 0
    p.loc[bad, "total_assets"] = np.nan
    log.append(("5. Tổng tài sản <= 0 chuyển thành thiếu", int(bad.sum())))
    p = p[p["total_assets"].notna()].copy()
    log.append(("6. Sau khi bỏ dòng không có số liệu bảng cân đối", len(p)))
    assert not p.duplicated(["ticker", "year"]).any()
    return p.reset_index(drop=True), log


def add_features(p):
    d = lambda a, b: p[a] / p[b].replace(0, np.nan)
    p["SIZE"] = np.log(p["total_assets"].where(p["total_assets"] > 0))
    p["CR"] = d("current_assets", "current_liabilities")
    p["DR"] = d("total_liabilities", "total_assets")
    p["ROA"] = d("net_income", "total_assets")
    p["OPM"] = d("operating_profit", "revenue")
    p["ICR"] = p["operating_profit"] / p["interest_expense"].abs().replace(0, np.nan)
    p["CFO_TL"] = d("cfo", "total_liabilities")
    p["ATO"] = d("revenue", "total_assets")
    p["CASH"] = d("cash", "current_liabilities")
    p[FEATURES] = p[FEATURES].replace([np.inf, -np.inf], np.nan)
    return p


def add_labels(p, min_flags=RISK_MIN_FLAGS):
    valid = p[["equity", "net_income", "cfo"]].notna().all(axis=1)
    p["flags_now"] = np.where(valid, (p.equity < 0).astype(int) + (p.net_income < 0).astype(int)
                              + (p.cfo < 0).astype(int), np.nan)
    nxt = p[["ticker", "year", "flags_now"]].rename(columns={"flags_now": "flags_next"})
    nxt["year"] -= 1                                 # dấu hiệu năm sau gắn vào dòng năm nay
    p = p.drop(columns=["flags_next"], errors="ignore").merge(nxt, on=["ticker", "year"], how="left")
    p["Risk"] = np.where(p.flags_next.notna(), (p.flags_next >= min_flags).astype(float), np.nan)
    p["risk_now"] = np.where(p.flags_now.notna(), (p.flags_now >= min_flags).astype(float), np.nan)
    return p


def survivorship(full, sample):
    rows = []
    for y in sorted(sample.year.unique())[:-1]:
        a = sample[sample.year == y]
        gone = ~a.ticker.isin(set(full[full.year == y + 1].ticker))
        rows.append({"year": y, "firm_years": len(a), "khong_co_nam_sau": int(gone.sum()),
                     "trong_do_dang_rui_ro": int((gone & (a.risk_now == 1)).sum())})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    raw, lib_years = load_raw()
    panel, log = clean_panel(raw)
    panel = add_labels(add_features(panel))          # nhãn tính trên mọi sàn, TRƯỚC khi lọc sàn
    restrict = SAMPLE == "hose_hnx" or (SAMPLE == "auto" and lib_years)
    sample = panel[panel.exchange.isin(["HOSE", "HNX"])].copy() if restrict else panel
    log.append(("7. Mẫu cuối " + ("(chỉ HOSE/HNX cho đồng nhất)" if restrict else "(mọi sàn)"), len(sample)))
    rep = pd.DataFrame(log, columns=["buoc", "gia_tri"])
    surv = survivorship(panel, sample)

    sample.to_csv(f"{OUT_DIR}/panel.csv", index=False, encoding="utf-8-sig")
    rep.to_csv(f"{OUT_DIR}/bao_cao_lam_sach.csv", index=False, encoding="utf-8-sig")
    surv.to_csv(f"{OUT_DIR}/kiem_tra_song_sot.csv", index=False, encoding="utf-8-sig")
    meta = {"years": YEARS, "library_years": lib_years, "sample": "HOSE/HNX" if restrict else "Tất cả sàn",
            "risk_min_flags": RISK_MIN_FLAGS,
            "source_by_year": sample.groupby("year").source.first().to_dict()}
    json.dump(meta, open(f"{OUT_DIR}/meta_du_lieu.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    pd.set_option("display.width", 200)
    print("\nBáo cáo làm sạch:\n" + rep.to_string(index=False))
    print("\nSố doanh nghiệp theo năm và sàn:\n", sample.groupby(["year", "exchange"]).size().unstack().to_string())
    print("\nNhãn rủi ro năm sau:\n", sample[sample.Risk.notna()].groupby("year").Risk
          .agg(n="size", rui_ro="sum", ty_le="mean").round(3).to_string())
    print("\nDòng không có năm sau (sai lệch người sống sót):\n", surv.to_string(index=False))
    print("\nTỷ lệ thiếu của 9 chỉ tiêu (%):\n", (sample[FEATURES].isna().mean() * 100).round(1).to_string())
    print(f"\nĐã lưu {OUT_DIR}/panel.csv ({len(sample):,} dòng). Bước tiếp: python mo_hinh.py")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
