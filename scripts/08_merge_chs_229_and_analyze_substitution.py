#!/usr/bin/env python3
"""
Merge 7 18-year (2008-2025) 229-district Community Health Survey (CHS) age-standardized behavioral tables
into 15_SUPER_MASTER_전국229시군구_교육학습건강행동_2011_2025.csv,
and compute cross-domain correlations (Education / Library / PAPS 21.4M / After-School <-> CHS Walking / PA / Obesity / Stress / Depression)
plus Youth Smartphone Dependence breakdown (2020-2024).
"""
import os, re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = os.environ.get("SNU_CTL_BASE", ".")
RAW_TU = os.path.join(BASE, "01_Raw_Data", "kosis_timeuse_behavior")
PROC = os.path.join(BASE, "02_Processed_Datasets")
RES = os.path.join(BASE, "04_Analysis_Results")

sup = pd.read_csv(os.path.join(PROC, "13_SUPER_MASTER_전국229시군구_교육학습사회경제_2011_2025.csv"))
sup["sig_cd"] = sup["sig_cd"].astype(str)

# Build clean lookup from (sido_short, sigungu_name) -> sig_cd
sido_map = {
    "서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천",
    "광주광역시": "광주", "대전광역시": "대전", "울산광역시": "울산", "세종특별자치시": "세종",
    "경기도": "경기", "강원도": "강원", "강원특별자치도": "강원",
    "충청북도": "충북", "충청남도": "충남",
    "전라북도": "전북", "전북특별자치도": "전북", "전라남도": "전남",
    "경상북도": "경북", "경상남도": "경남", "제주특별자치도": "제주",
}

ref229 = sup[["sig_cd", "sido", "sigungu"]].drop_duplicates().copy()
ref229["sido_s"] = ref229["sido"].map(lambda x: sido_map.get(str(x), str(x)[:2]))
# Build exact lookup dict: (sido_s, sigungu) -> sig_cd AND unique sigungu -> sig_cd
key_to_cd = {}
nm_counts = ref229["sigungu"].value_counts()
unique_nm_to_cd = {}
for _, r in ref229.iterrows():
    key_to_cd[(r["sido_s"], r["sigungu"])] = r["sig_cd"]
    if nm_counts[r["sigungu"]] == 1:
        unique_nm_to_cd[r["sigungu"]] = r["sig_cd"]

# Also map parent city names to sub-gu? No, CHS reports BOTH sub-gu (수원시 장안구) or보건소!
# Let's inspect CHS C1_NM structure first from one file
sample_chs = pd.read_csv(os.path.join(RAW_TU, "DT_H_EX_WALK_CHS_시군구_걷기실천율_2008_2025.csv"), low_memory=False)
print("CHS columns:", list(sample_chs.columns))
print("CHS ITM_NM unique:", sample_chs["ITM_NM"].unique().tolist())
print("CHS C1_NM sample (first 40):", sample_chs["C1_NM"].dropna().unique()[:40].tolist())
print("CHS C1 codes sample:", sample_chs[["C1", "C1_NM"]].drop_duplicates().head(35).to_string(index=False))

# CHS C1 codes follow hierarchical prefixes! Let's check mapping via C1_NM sequence (sido header rows precede their districts!)
def parse_chs_file(fp, col_name):
    df = pd.read_csv(fp, low_memory=False)
    # Prefer age-standardized rate ('표준화율')
    sub = df[df["ITM_NM"] == "표준화율"].copy()
    if len(sub) == 0:
        sub = df[df["ITM_NM"] == "조율"].copy()
    sub["val"] = pd.to_numeric(sub["DT"], errors="coerce")
    sub["year"] = pd.to_numeric(sub["PRD_DE"], errors="coerce")
    sub = sub.dropna(subset=["val", "year"])
    sub["year"] = sub["year"].astype(int)

    # Map C1 code prefix to sido using C1 hierarchy (first 2 digits or ordered table)
    # Build C1 -> sido_s from rows where C1_NM is in sido_map
    code_sido = {}
    for _, r in df[["C1", "C1_NM"]].drop_duplicates().iterrows():
        nm = str(r["C1_NM"]).strip()
        if nm in sido_map:
            code_sido[str(r["C1"]).strip()] = sido_map[nm]
    # Usually C1 is like "11" (서울) and subdistricts start with "11" or "1101"
    # Better: check prefix match from longest C1 sido key
    sido_prefixes = sorted(code_sido.items(), key=lambda x: -len(x[0]))

    def match_cd(c1, c1_nm):
        c1s = str(c1).strip()
        nm = str(c1_nm).strip()
        if nm in sido_map and nm != "세종특별자치시":
            return None
        if nm == "세종특별자치시" or nm == "세종시":
            return key_to_cd.get(("세종", "세종시")) or key_to_cd.get(("세종", "세종특별자치시"))
        # Determine sido from C1 prefix
        sido_s = None
        for pref, ss in sido_prefixes:
            if c1s.startswith(pref):
                sido_s = ss
                break
        # Clean 보건소 / sub-gu suffixes: e.g. "수원시 장안구" -> "수원시" if 229 has 수원시, OR exact match first!
        cand_nms = [nm]
        # Remove 보건소 / 동부 / 서부 etc.
        nm_clean = re.sub(r"\s*(보건소|보건의료원)$", "", nm).strip()
        if nm_clean != nm:
            cand_nms.append(nm_clean)
        if " " in nm_clean:
            cand_nms.append(nm_clean.split()[0])
            cand_nms.append(nm_clean.replace(" ", ""))
        # Special case: 제주시 동부/서부, 서귀포시 동부/서부, 마산/진해/창원
        for base_city in ["제주시", "서귀포시", "수원시", "성남시", "안양시", "안산시", "고양시", "용인시",
                          "청주시", "천안시", "전주시", "포항시", "창원시", "부천시", "화성시", "남양주시", "평택시", "진주시", "구미시", "경주시", "목포시", "여수시", "순천시", "군산시", "익산시", "원주시", "춘천시", "강릉시"]:
            if nm_clean.startswith(base_city):
                cand_nms.append(base_city)
        if nm_clean.startswith("마산") or nm_clean.startswith("진해"):
            cand_nms.append("창원시")
        if nm_clean.startswith("청원군"):
            cand_nms.append("청주시")
        if nm_clean == "군위군":
            for ss_try in ["대구", "경북"]:
                if (ss_try, "군위군") in key_to_cd:
                    return key_to_cd[(ss_try, "군위군")]
        for c in cand_nms:
            if sido_s and (sido_s, c) in key_to_cd:
                return key_to_cd[(sido_s, c)]
        for c in cand_nms:
            if c in unique_nm_to_cd:
                return unique_nm_to_cd[c]
        return None

    # Pre-map unique (C1, C1_NM) pairs
    uniq_c = sub[["C1", "C1_NM"]].drop_duplicates().copy()
    uniq_c["sig_cd"] = [match_cd(r["C1"], r["C1_NM"]) for _, r in uniq_c.iterrows()]
    sub = sub.merge(uniq_c, on=["C1", "C1_NM"], how="left")
    matched = sub.dropna(subset=["sig_cd"])
    agg = matched.groupby(["sig_cd", "year"], as_index=False)["val"].mean().rename(columns={"val": col_name})
    print(f"  [{col_name}] matched unique sig_cd = {agg['sig_cd'].nunique()}/229, years = {agg['year'].min()}-{agg['year'].max()}, rows = {len(agg)}")
    return agg

CHS_FILES = [
    ("DT_H_EX_PHY_CHS_시군구_중강도이상신체활동_2009_2025.csv", "chs_modvig_pa_pct"),
    ("DT_H_EX_WALK_CHS_시군구_걷기실천율_2008_2025.csv", "chs_walking_pct"),
    ("DT_H_OBE_OBE_CHS_시군구_비만율_2008_2025.csv", "chs_obesity_pct"),
    ("DT_H_MENTAL_STRESS_CHS_시군구_스트레스인지율_2008_2025.csv", "chs_stress_pct"),
    ("DT_H_MENTAL_DEPRESS_CHS_시군구_우울감경험률_2008_2025.csv", "chs_depression_pct"),
    ("DT_117075_H_MENTAL_DEPRESS_SYM_CHS_시군구_우울증상유병률_2017_2025.csv", "chs_depress_sym_pct"),
    ("DT_117075_H_HEALTHY_CHS_시군구_건강생활실천율_2008_2025.csv", "chs_healthy_life_pct"),
]

merged = sup.copy()
for fn, col in CHS_FILES:
    fp = os.path.join(RAW_TU, fn)
    if os.path.exists(fp):
        a = parse_chs_file(fp, col)
        merged = merged.merge(a, on=["sig_cd", "year"], how="left")

out_master = os.path.join(PROC, "15_SUPER_MASTER_전국229시군구_교육학습건강행동_2011_2025.csv")
merged.to_csv(out_master, index=False, encoding="utf-8-sig")
print(f"\n[SAVED SUPER-MASTER 15] shape = {merged.shape} -> {out_master}")

# Cross-Domain 229-District Correlations (2019-2024 district means)
sub19 = merged[(merged["year"] >= 2019) & (merged["year"] <= 2024)].copy()
sub19["paps_low_pct"] = 100.0 * sub19["paps_lowfit_n"] / sub19["paps_total_n"].replace(0, np.nan)
sub19["lib_loans_pc"] = sub19["public_lib_loans_2024"] / sub19["pop_total"].replace(0, np.nan)
d_agg = sub19.groupby("sig_cd", as_index=False).agg(
    paps_low_pct=("paps_low_pct", "mean"),
    afterschool_pct=("afterschool_part_pct", "mean"),
    hagwon_per_1k=("hagwon_per_1k", "mean"),
    lib_loans_pc=("lib_loans_pc", "mean"),
    adult_ba25=("adult_ba_plus_pct_2025", "mean"),
    chs_walking=("chs_walking_pct", "mean"),
    chs_modvig_pa=("chs_modvig_pa_pct", "mean"),
    chs_obesity=("chs_obesity_pct", "mean"),
    chs_stress=("chs_stress_pct", "mean"),
    chs_depression=("chs_depression_pct", "mean"),
    chs_healthy=("chs_healthy_life_pct", "mean"),
    ur3=("ur3", "first"),
)

edu_vars = ["paps_low_pct", "lib_loans_pc", "afterschool_pct", "hagwon_per_1k", "adult_ba25"]
chs_vars = ["chs_walking", "chs_modvig_pa", "chs_obesity", "chs_stress", "chs_depression", "chs_healthy"]
corr_rows = []
for ev in edu_vars:
    for cv in chs_vars:
        tmp = d_agg[[ev, cv]].dropna()
        if len(tmp) >= 30:
            r, p = spearmanr(tmp[ev], tmp[cv])
            corr_rows.append({"edu_outcome": ev, "chs_behavior": cv, "n_districts": len(tmp), "spearman_r": round(r, 3), "p_val": round(p, 5)})
cdf = pd.DataFrame(corr_rows)
cdf.to_csv(os.path.join(RES, "Table_CrossDomain_229SGG_Education_PAPS_vs_CHS_Behavior.csv"), index=False, encoding="utf-8-sig")
print("\n=== 229-DISTRICT CROSS-DOMAIN CORRELATIONS (|r| >= 0.20) ===")
print(cdf[cdf["spearman_r"].abs() >= 0.20].sort_values("spearman_r").to_string(index=False))

# Urban-Rural 3-tier gradient of CHS behaviors
print("\n=== 229-DISTRICT CHS BEHAVIOR GRADIENT BY URBAN-RURAL 3-TIER (2019-2024 MEAN) ===")
print(d_agg.groupby("ur3")[["paps_low_pct", "lib_loans_pc", "chs_walking", "chs_modvig_pa", "chs_obesity", "chs_stress", "chs_depression", "chs_healthy"]].median().round(2).to_string())

# Also inspect Youth Smartphone Dependence (DT_402002_2020F003)
sp_fp = os.path.join(RAW_TU, "DT_402002_2020F003_청소년_스마트폰의존도_2020_2024.csv")
if os.path.exists(sp_fp):
    sp = pd.read_csv(sp_fp, low_memory=False)
    print("\n=== YOUTH SMARTPHONE DEPENDENCE (DT_402002_2020F003) ===")
    for c in sp.columns:
        if c.endswith("_NM"):
            print(f"  {c}: {sp[c].dropna().unique()[:15].tolist()}")
    sp["DT_num"] = pd.to_numeric(sp["DT"], errors="coerce")
    # Print latest year (2024) by C1_NM (region/urban-rural/grade)
    sp24 = sp[sp["PRD_DE"].astype(str) == "2024"]
    if len(sp24) > 0:
        print(sp24[["C1_NM", "C2_NM", "ITM_NM", "DT_num"]].head(30).to_string(index=False))