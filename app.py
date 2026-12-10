# -*- coding: utf-8 -*-
"""
시공업체 평가 결과 보고 (2026년 시공분) - 보고서 수치 자동 집계 코드
 - 입력 : 우수 시공업체 포상 엑셀의 '작업1_raw' 시트 (연사용예정량·집계대상 열이 계산돼 있는 시트)
 - 출력 : 보고서 Ⅰ~Ⅴ 표(콘솔 + 엑셀 + 워드)
사용법 : python report_2026.py "우수 시공업체 포상.xlsx"
         (선택) 두 번째 인자로 팀별평가표 최종 엑셀을 주면 '종합' 시트의 점수를 읽어 Ⅲ를 채움
필요 패키지 : pandas openpyxl python-docx
"""
import sys
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

SRC   = sys.argv[1] if len(sys.argv) > 1 else "우수 시공업체 포상.xlsx"
FINAL = sys.argv[2] if len(sys.argv) > 2 else None
OUT_XLSX = "보고서_집계표_2026.xlsx"
OUT_DOCX = "시공업체 평가 결과 보고 2026년 시공분.docx"

MIN_CNT, MIN_USE, AWARD_MIN = 10, 100000, 70
REG_COUNT = 247                      # 1종 등록업체수 (리스트 248곳 - 등록말소 1곳) : 수기 입력
USES = ["공동주택", "단독주택", "산업용", "업무용", "열병합용", "영업용", "수송용"]

# 팀별평가표 '종합' 최종값 (경영일반, 수요개발관리, 품질관리, 감점) - FINAL 파일이 없을 때 사용
EVAL = {
    "(주)대경지엔에스":     (3, 26, 45, 0), "보민에너지(주)":       (4, 24, 37, 0),
    "금강에너지 주식회사":  (2, 26, 37, 0), "(주)삼우":             (4, 38, 23, 0),
    "주식회사삼주이엔지":   (5, 16, 37, 0), "(주)대영이엔에스":     (4, 16, 30, 0),
    "디에스이앤씨(주)":     (5, 14, 16, 0),
}
# 배관진단팀 품질관리 세부 (부적합 건수, 대상수, 이관 건수, 대상수)
QUAL = {
    "(주)대경지엔에스": (1, 67, 55, 56),   "보민에너지(주)": (1, 202, 186, 198),
    "금강에너지 주식회사": (5, 301, 82, 159), "(주)삼우": (12, 261, 74, 133),
    "주식회사삼주이엔지": (2, 330, 167, 239), "(주)대영이엔에스": (3, 121, 63, 91),
    "디에스이앤씨(주)": (2, 31, 11, 21),
}

# ───────────────────────── 1. 데이터 읽기 ─────────────────────────
df = pd.read_excel(SRC, sheet_name="작업1_raw")
df.columns = [str(c).replace("\n", " ") for c in df.columns]
col_use   = "연사용예정량(㎥)"
col_agg   = [c for c in df.columns if c.startswith("집계대상") and "수송용" not in c][0]   # 수송용 포함
col_agg_x = [c for c in df.columns if c.startswith("집계대상") and "수송용" in c][0]       # 수송용 제외
df[col_use] = pd.to_numeric(df[col_use], errors="coerce").fillna(0)
type1 = df["업종"].astype(str).str.contains("제1종")
agg   = df[df[col_agg_x] == 1]                                   # 평가 집계 대상(1종·아파트 제외·당해연도·수송용 제외)

# 연립/다세대는 분석용으로 용도를 '단독주택'으로 바꿨으므로, 보고서 Ⅰ(원자료 용도 기준)에서는 공동주택으로 되돌려 집계
df["용도_원본"] = df["용도"]
_m = df["자체업종명"].astype(str).str.contains("연립|다세대") & (df["용도"] == "단독주택")
df.loc[_m, "용도_원본"] = "공동주택"

def pct(a, b): return f"{a / b * 100:.1f}%"

# ───────────────────────── Ⅰ 시공현황 ─────────────────────────
t1_all = df["용도_원본"].value_counts().reindex(USES).fillna(0).astype(int)
t1_one = df[type1]["용도_원본"].value_counts().reindex(USES).fillna(0).astype(int)
n_all, n_one = int(t1_all.sum()), int(t1_one.sum())
T1 = pd.DataFrame([list(t1_all) + [n_all], [pct(v, n_all) for v in t1_all] + ["100.0%"]],
                  index=["시공실적(건)", "비중"], columns=USES + ["총합계"])
T1b = pd.DataFrame([list(t1_one) + [n_one]], index=["가스시설공사(제1종)"], columns=USES + ["총합계"])
firms_with = df[type1]["시공업체"].nunique()

# ───────────────────────── Ⅱ 평가 대상 ─────────────────────────
g = agg.groupby("시공업체").agg(전수=("계량기번호", "count"), 사용량=(col_use, "sum"))
tot_use = g["사용량"].sum()
cand = g[(g["전수"] >= MIN_CNT) & (g["사용량"] >= MIN_USE)].sort_values("사용량", ascending=False)
cand["순위"] = range(1, len(cand) + 1)
T2 = cand.reset_index()[["순위", "시공업체", "전수", "사용량"]]
sub = pd.DataFrame([["소계", "", cand["전수"].sum(), cand["사용량"].sum()]], columns=T2.columns)
T2 = pd.concat([T2, sub], ignore_index=True)
sub_note = f"{cand['사용량'].sum():,.0f}㎥ / 전체 {tot_use:,.0f}㎥ = {pct(cand['사용량'].sum(), tot_use)}"
# 수송용 포함 참고
tot_incl = df[df[col_agg] == 1][col_use].sum()

# ───────────────────────── Ⅲ 평가 결과 ─────────────────────────
ev = dict(EVAL)
if FINAL:                                            # 최종 평가표 '종합' 시트에서 읽기 (열 순서: 업체, 경영일반, 수요개발, 품질, 감점, 총점, 순위)
    s = pd.read_excel(FINAL, sheet_name="종합", header=None)
    for _, r in s.iterrows():
        if isinstance(r[0], str) and r[0] in cand.index and pd.notna(r[1]):
            ev[r[0]] = tuple(int(r[i]) for i in (1, 2, 3, 4))
rows = []
for firm in cand.index:
    a, b, c, d = ev[firm]
    rows.append([firm, a, b, c, d, a + b + c - d])
T3 = pd.DataFrame(rows, columns=["시공업체", "경영일반(5)", "수요개발관리(50)", "품질관리(45)", "감점", "총점"])
T3["순위"] = T3["총점"].rank(method="min", ascending=False).astype(int)
T3["_u"] = T3["시공업체"].map(cand["사용량"])
T3 = T3.sort_values(["순위", "_u"], ascending=[True, False])[["순위", "시공업체", "경영일반(5)", "수요개발관리(50)", "품질관리(45)", "감점", "총점"]]
rows = []
for firm, (nb, nt, ib, it) in QUAL.items():
    if firm in cand.index:
        rows.append([firm, f"{nb} / {nt}", f"{nb/nt*100:.1f}%", f"{ib} / {it}", f"{ib/it*100:.1f}%"])
T3b = pd.DataFrame(rows, columns=["시공업체", "부적합 건수/대상수", "부적합 비율", "이관 건수/대상수", "이관율"])
top = T3.iloc[0]
winner = top["시공업체"] if top["총점"] >= AWARD_MIN and (T3["순위"] == 1).sum() == 1 else None

# ───────────────────────── Ⅳ 포상 계획 ─────────────────────────
biz = agg[agg["용도"] == "영업용"].groupby("시공업체").agg(전수=("계량기번호", "count"), 사용량=(col_use, "sum"))
biz = biz.sort_values("사용량", ascending=False)
elig = [f for f in biz.index if f in cand.index]                      # 평가대상 중 영업용 순위
special = next((f for f in elig if f != winner), None)                # 우수업체 제외 영업용 최상위

def detail(firm):
    d = agg[agg["시공업체"] == firm]
    rows = []
    for u in USES:
        x = d[d["용도"] == u]
        if len(x): rows.append([firm if not rows else "", u, len(x), x[col_use].sum()])
    rows.append(["", "소계", len(d), d[col_use].sum()])
    return pd.DataFrame(rows, columns=["시공업체", "용도", "전수", "사용량(㎥)"])

def top_customers(firm, use, n=3):
    x = agg[(agg["시공업체"] == firm) & (agg["용도"] == use)]
    y = x.groupby("고객명").agg(전수=("계량기번호", "count"), 사용량=(col_use, "sum")).sort_values("사용량", ascending=False).head(n)
    return "; ".join(f"{k} ({int(r.전수)}전, {r.사용량:,.0f}㎥)" for k, r in y.iterrows())

# ───────────────────────── Ⅴ 별첨 (영업용 top10) ─────────────────────────
tot_by_firm = g
rows = []
for i, (firm, r) in enumerate(biz.head(10).iterrows(), 1):
    ok = firm in cand.index
    note = "우수업체" if firm == winner else ("선정" if firm == special else ("" if ok else "선정 기준 미달"))
    rows.append([i, firm, r["사용량"], int(r["전수"]), note])
T5 = pd.DataFrame(rows, columns=["순위", "시공업체", "영업용 사용량(㎥)", "영업용 전수", "비고"])

# ───────────────────────── 출력 ─────────────────────────
pd.set_option("display.width", 220, "display.max_columns", 30, "display.float_format", "{:,.0f}".format)
print("Ⅰ 시공현황 : 전체", n_all, "/ 1종", n_one, f"({pct(n_one, n_all)})", "/ 시공실적 有 업체", firms_with)
print(T1.to_string()); print(T1b.to_string())
print("\nⅡ 평가대상\n", T2.to_string(index=False), "\n", sub_note, f"(수송용 포함 시 전체 {tot_incl:,.0f}㎥)")
print("\nⅢ 평가결과\n", T3.to_string(index=False)); print(T3b.to_string(index=False))
print("\nⅣ 포상 : 우수업체 =", winner, "/ 특별포상 =", special)
for f in [x for x in (winner, special) if x]:
    print(detail(f).to_string(index=False))
    for u in ["산업용", "업무용", "영업용"]:
        print("  ", u, ":", top_customers(f, u))
print("\nⅤ 별첨\n", T5.to_string(index=False))

with pd.ExcelWriter(OUT_XLSX) as w:
    T1.to_excel(w, "Ⅰ_용도별"); T1b.to_excel(w, "Ⅰ_1종")
    T2.to_excel(w, "Ⅱ_평가대상", index=False); T3.to_excel(w, "Ⅲ_평가결과", index=False)
    T3b.to_excel(w, "Ⅲ_품질세부", index=False)
    for f in [x for x in (winner, special) if x]: detail(f).to_excel(w, f"Ⅳ_{f[:8]}", index=False)
    T5.to_excel(w, "Ⅴ_영업용top10", index=False)

# ───────────────────────── 워드 ─────────────────────────
d = Document()
for s in d.sections: s.left_margin = s.right_margin = Cm(2); s.top_margin = s.bottom_margin = Cm(2)
st = d.styles["Normal"]; st.font.name = "맑은 고딕"; st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "맑은 고딕")
def H(t, lv=1):
    h = d.add_heading(t, lv)
    for r in h.runs: r.font.name = "맑은 고딕"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "맑은 고딕")
def P(t, bold=False): d.add_paragraph().add_run(t).bold = bold
def B(t): d.add_paragraph(t, style="List Bullet")
def T(df_, idx=False):
    df_ = df_.reset_index() if idx else df_
    t = d.add_table(rows=len(df_) + 1, cols=len(df_.columns)); t.style = "Table Grid"
    for j, c in enumerate(df_.columns):
        cell = t.cell(0, j); cell.text = ""; r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(9)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, row in enumerate(df_.itertuples(index=False), 1):
        for j, v in enumerate(row):
            cell = t.cell(i, j); cell.text = ""
            s = f"{v:,.0f}" if isinstance(v, (int, float)) and not isinstance(v, bool) and j >= 2 else str(v)
            r = cell.paragraphs[0].add_run(s); r.font.size = Pt(9)
            if j >= 2: cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    d.add_paragraph()

d.add_heading("시공업체 평가 결과 보고 (2026년 시공분)", 0)
H("Ⅰ 2026년 시공현황 (2025.12 ~ 2026.11)")
P(f"시공실적(전수) 총 {n_all:,}건, 공동주택 {pct(t1_all['공동주택'], n_all)}"); T(T1, True)
P(f"시공업체 현황(1종): 등록업체수 {REG_COUNT}, 시공실적 有 업체 {firms_with}")
P(f"가스시설시공사(제1종) 시공실적 : {n_one:,}건 ({pct(n_one, n_all)})"); T(T1b, True)
H("Ⅱ 시공업체 평가 대상")
B(f"시공실적 {MIN_CNT}전 이상, 연 사용예정량 {MIN_USE:,}㎥ 이상 가스시설공사(제1종) 업체 (아파트·수송용 제외)")
B(f"시공실적 있는 {firms_with}개 업체 중 {len(cand)}개 업체 평가 대상 선정"); T(T2); P("소계 비율: " + sub_note)
H("Ⅲ 시공업체 평가 결과"); T(T3); T(T3b)
if winner: B(f"상위 1개 업체(배점 {AWARD_MIN}점 이상) 연말 우수 시공업체 시상 가능 → {winner} {int(top['총점'])}점")
H("Ⅳ 포상 계획")
B(f"우수업체 : {winner}"); B(f"특별포상 : {special} (영업용 1위)")
for lab, f in (("우수업체", winner), ("특별포상", special)):
    if f:
        P(f"◇ {lab} : {f}", True); T(detail(f))
        for u in ["산업용", "업무용", "영업용"]: B(f"{u} : {top_customers(f, u)}")
H("Ⅴ 별 첨"); P("영업용 신규 수요 확대 공헌 업체 표창", True); T(T5)
d.save(OUT_DOCX)
print("\n저장:", OUT_XLSX, "/", OUT_DOCX)
