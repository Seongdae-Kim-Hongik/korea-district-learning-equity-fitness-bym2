#!/usr/bin/env python3
"""
Collect Time-Use (156 behaviors: urban/rural & 17 sidos, 2019 & 2024; student level 1999-2024)
AND 18-year 229-district Community Health Survey (CHS: physical activity, walking, obesity, stress, depression)
via KOSIS Open API, then build the Time-Use Substitution Table and Upgraded 229-District Super-Master.
"""
import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("EXT_DATA_PATH", "data"))
from kosis_api import fetch_table, fetch_split

BASE = os.environ.get("SNU_CTL_BASE", ".")
OUT_DIR = os.path.join(BASE, "01_Raw_Data", "kosis_timeuse_behavior")
PROC_DIR = os.path.join(BASE, "02_Processed_Datasets")
RES_DIR = os.path.join(BASE, "04_Analysis_Results")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

TABLES = [
    # 1. Time-Use Survey (24-hour full decomposition: reading/study vs smartphone/video/games/sports/sleep)
    ("101", "DT_2019_052_1TM1201X", "2019", "2024", "F", "생활시간_지역별_동부읍면부_17시도_156행동_2019_2024"),
    ("101", "DT_1TS202010",         "1999", "2024", "F", "생활시간_학생학교급별_평균시간_1999_2024"),
    ("101", "DT_1TS202004",         "1999", "2024", "F", "생활시간_연령대별_평균시간_1999_2024"),
    # 2. 229-District CHS 18-Year Health & Lifestyle Behavior Panel (2008-2025)
    ("177", "DT_H_EX_PHY",                   "2009", "2025", "Y", "CHS_시군구_중강도이상신체활동_2009_2025"),
    ("177", "DT_H_EX_WALK",                  "2008", "2025", "Y", "CHS_시군구_걷기실천율_2008_2025"),
    ("177", "DT_H_OBE_OBE",                  "2008", "2025", "Y", "CHS_시군구_비만율_2008_2025"),
    ("177", "DT_H_MENTAL_STRESS",            "2008", "2025", "Y", "CHS_시군구_스트레스인지율_2008_2025"),
    ("177", "DT_H_MENTAL_DEPRESS",           "2008", "2025", "Y", "CHS_시군구_우울감경험률_2008_2025"),
    ("177", "DT_117075_H_MENTAL_DEPRESS_SYM","2017", "2025", "Y", "CHS_시군구_우울증상유병률_2017_2025"),
    ("177", "DT_117075_H_HEALTHY",           "2008", "2025", "Y", "CHS_시군구_건강생활실천율_2008_2025"),
    # 3. Digital / Internet / Youth Smartphone Dependence
    ("101", "DT_1YL202101E",        "2001", "2025", "Y", "시도별_인터넷이용률_2001_2025"),
    ("402", "DT_402002_2020F003",   "2020", "2024", "Y", "청소년_스마트폰의존도_2020_2024"),
]

summary = []
for org_id, tbl_id, p0, p1, prd_se, label in TABLES:
    out_fp = os.path.join(OUT_DIR, f"{tbl_id}_{label}.csv")
    if os.path.exists(out_fp) and os.path.getsize(out_fp) > 500:
        df_ex = pd.read_csv(out_fp, nrows=5)
        print(f"[SKIP] {tbl_id} ({label})", flush=True)
        summary.append((tbl_id, label, -1, len(df_ex.columns), "CACHED"))
        continue
    print(f"[START] {tbl_id} ({p0}~{p1}, {prd_se}) — {label}", flush=True)
    try:
        try:
            df = fetch_table(org_id, tbl_id, p0, p1, prdSe=prd_se)
        except Exception as e:
            if any(k in str(e) for k in ["40,000", "40000", "한도", "err 31", "31"]):
                print(f"  .. >40k cells, using fetch_split", flush=True)
                df = fetch_split(org_id, tbl_id, p0, p1, prdSe=prd_se)
            else:
                raise
        df.to_csv(out_fp, index=False, encoding="utf-8-sig")
        print(f"[DONE] {tbl_id} -> {df.shape}", flush=True)
        summary.append((tbl_id, label, len(df), len(df.columns), "OK"))
    except Exception as ex:
        print(f"[FAIL] {tbl_id}: {str(ex)[:200]}", flush=True)
        summary.append((tbl_id, label, 0, 0, str(ex)[:120]))
    time.sleep(0.4)

print("\n=== TIME-USE & CHS DOWNLOAD SUMMARY ===")
print(pd.DataFrame(summary, columns=["tbl_id", "label", "rows", "cols", "status"]).to_string(index=False))

# ==============================================================================
# PART 2: ANALYZE 24-HOUR TIME-USE SUBSTITUTION (동부 vs 읍면부 & 서울 vs 지방)
# ==============================================================================
tu_fp = os.path.join(OUT_DIR, "DT_2019_052_1TM1201X_생활시간_지역별_동부읍면부_17시도_156행동_2019_2024.csv")
if os.path.exists(tu_fp):
    tu = pd.read_csv(tu_fp, low_memory=False)
    print("\n[TIME-USE COLUMNS]:", list(tu.columns))
    # Identify columns dynamically
    reg_col = [c for c in tu.columns if c.startswith("C") and c.endswith("_NM") and tu[c].astype(str).str.contains("읍면부").any()][0]
    act_col = [c for c in tu.columns if c.startswith("C") and c.endswith("_NM") and tu[c].astype(str).str.contains("수면").any()][0]
    day_col = [c for c in tu.columns if c.startswith("C") and c.endswith("_NM") and tu[c].astype(str).str.contains("요일평균").any()][0]
    sex_col = [c for c in tu.columns if c.startswith("C") and c.endswith("_NM") and tu[c].astype(str).str.contains("남자").any()][0]
    tu["DT_num"] = pd.to_numeric(tu["DT"], errors="coerce")

    sub = tu[(tu[day_col] == "요일평균") & (tu[sex_col] == "계")].copy()
    acts = sub[act_col].dropna().unique()
    print(f"Unique behaviors ({len(acts)}), media/reading/study/sports matches:")
    key_kws = ["학습", "독서", "책", "미디어", "영상", "동영상", "TV", "스마트", "인터넷", "게임", "스포츠", "운동", "걷기", "수면", "교제", "여가", "문화", "이동", "일", "가사"]
    matched_acts = [a for a in acts if any(k in str(a) for k in key_kws)]
    for a in matched_acts:
        print("  -", a)

    # Pivot: Behavior x (Region, Year) for 동부, 읍면부, 서울, 경기, 강원, 전남, 경북, 제주
    target_regs = ["동부", "읍면부", "서울", "경기", "강원", "충남", "전북", "전남", "경북", "경남", "제주"]
    sub_r = sub[sub[reg_col].isin(target_regs) & sub[act_col].isin(matched_acts)].copy()
    piv = sub_r.pivot_table(index=act_col, columns=["PRD_DE", reg_col], values="DT_num", aggfunc="first")
    # Also build clean summary comparing 2024 동부 vs 읍면부 and 서울 vs 전남/경북
    sub24 = sub[sub["PRD_DE"].astype(str) == "2024"].pivot_table(index=act_col, columns=reg_col, values="DT_num", aggfunc="first")
    sub19 = sub[sub["PRD_DE"].astype(str) == "2019"].pivot_table(index=act_col, columns=reg_col, values="DT_num", aggfunc="first")
    if "동부" in sub24.columns and "읍면부" in sub24.columns:
        comp = pd.DataFrame({
            "behavior": sub24.index,
            "urban_dong_2019_min": sub19["동부"].reindex(sub24.index).values if "동부" in sub19.columns else np.nan,
            "rural_eupmyeon_2019_min": sub19["읍면부"].reindex(sub24.index).values if "읍면부" in sub19.columns else np.nan,
            "urban_dong_2024_min": sub24["동부"].values,
            "rural_eupmyeon_2024_min": sub24["읍면부"].values,
            "seoul_2024_min": sub24["서울"].values if "서울" in sub24.columns else np.nan,
            "jeonnam_2024_min": sub24["전남"].values if "전남" in sub24.columns else np.nan,
            "gyeongbuk_2024_min": sub24["경북"].values if "경북" in sub24.columns else np.nan,
        })
        comp["rural_minus_urban_2024_min"] = (comp["rural_eupmyeon_2024_min"] - comp["urban_dong_2024_min"]).round(1)
        comp["seoul_minus_jeonnam_2024_min"] = (comp["seoul_2024_min"] - comp["jeonnam_2024_min"]).round(1)
        comp_out = os.path.join(RES_DIR, "Table_TimeUse_UrbanRural_and_Sido_Substitution_2019_2024.csv")
        comp.to_csv(comp_out, index=False, encoding="utf-8-sig")
        print("\n=== [2024 TIME-USE SUBSTITUTION: 동부(도시) vs 읍면부(농어촌) & 서울 vs 전남/경북] ===")
        show = comp[comp["behavior"].isin(matched_acts)].sort_values("rural_minus_urban_2024_min")
        print(show[["behavior", "urban_dong_2024_min", "rural_eupmyeon_2024_min", "rural_minus_urban_2024_min", "seoul_2024_min", "jeonnam_2024_min"]].to_string(index=False))

# Also print student-level 1999-2024 trajectory if downloaded
stu_fp = os.path.join(OUT_DIR, "DT_1TS202010_생활시간_학생학교급별_평균시간_1999_2024.csv")
if os.path.exists(stu_fp):
    stu = pd.read_csv(stu_fp, low_memory=False)
    print("\n[STUDENT TIME-USE 1999-2024] shape:", stu.shape, "cols:", [c for c in stu.columns if c.endswith("_NM")])
