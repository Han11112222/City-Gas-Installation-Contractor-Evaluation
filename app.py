# -*- coding: utf-8 -*-
"""
시공업체 평가 결과 보고 (2026년 시공분) - 보고서 수치 자동 집계 (Streamlit)
 - 엑셀 업로드('작업1_raw' 시트 포함) → 보고서 Ⅰ~Ⅴ 표 표시 + 워드/엑셀 다운로드
 - 저장소에 같은 폴더에 '우수 시공업체 포상.xlsx'가 있으면 업로드 없이 자동 사용
requirements.txt : streamlit pandas openpyxl python-docx
"""
import io, os, glob
import pandas as pd
import streamlit as st
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

st.set_page_config(page_title="시공업체 평가 결과 보고", layout="wide")
MIN_CNT, MIN_USE, AWARD_MIN = 10, 100000, 70
USES = ["공동주택", "단독주택", "산업용", "업무용", "열병합용", "영업용", "수송용"]
EVAL = {  # 팀별평가표 '종합' 최종값 (경영일반, 수요개발관리, 품질관리, 감점)
    "(주)대경지엔에스": (3, 26, 45, 0), "보민에너지(주)": (4, 24, 37, 0),
    "금강에너지 주식회사": (2, 26, 37, 0), "(주)삼우": (4, 38, 23, 0),
    "주식회사삼주이엔지": (5, 16, 37, 0), "(주)대영이엔에스": (4, 16, 30, 0),
    "디에스이앤씨(주)": (5, 14, 16, 0)}
QUAL = {  # 배관진단팀 (부적합 건수, 대상수, 이관 건수, 대상수)
    "(주)대경지엔에스": (1, 67, 55, 56), "보민에너지(주)": (1, 202, 186, 198),
    "금강에너지 주식회사": (5, 301, 82, 159), "(주)삼우": (12, 261, 74, 133),
    "주식회사삼주이엔지": (2, 330, 167, 239), "(주)대영이엔에스": (3, 121, 63, 91),
    "디에스이앤씨(주)": (2, 31, 11, 21)}


def pct(a, b):
    return f"{a / b * 100:.1f}%"


@st.cache_data(show_spinner="raw 데이터 읽는 중...")
def load_raw(data: bytes):
    df = pd.read_excel(io.BytesIO(data), sheet_name="작업1_raw")
    df.columns = [str(c).replace("\n", " ") for c in df.columns]
    return df


def build(df, reg_count):
    col_use = "연사용예정량(㎥)"
    col_agg = [c for c in df.columns if c.startswith("집계대상") and "수송용" not in c][0]
    col_agg_x = [c for c in df.columns if c.startswith("집계대상") and "수송용" in c][0]
    df = df.copy()
    df[col_use] = pd.to_numeric(df[col_use], errors="coerce").fillna(0)
    type1 = df["업종"].astype(str).str.contains("제1종")
    # 연립/다세대는 분석용으로 단독주택 처리돼 있으므로 Ⅰ(원자료 기준)에서는 공동주택으로 되돌림
    df["용도_원본"] = df["용도"]
    m = df["자체업종명"].astype(str).str.contains("연립|다세대") & (df["용도"] == "단독주택")
    df.loc[m, "용도_원본"] = "공동주택"
    agg = df[df[col_agg_x] == 1]

    R = {}
    a = df["용도_원본"].value_counts().reindex(USES).fillna(0).astype(int)
    o = df[type1]["용도_원본"].value_counts().reindex(USES).fillna(0).astype(int)
    na, no = int(a.sum()), int(o.sum())
    R["n_all"], R["n_one"] = na, no
    R["firms_with"] = df[type1]["시공업체"].nunique()
    R["T1"] = pd.DataFrame([list(a) + [na], [pct(v, na) for v in a] + ["100.0%"]],
                           index=["시공실적(건)", "비중"], columns=USES + ["총합계"])
    R["T1b"] = pd.DataFrame([list(o) + [no]], index=["가스시설공사(제1종)"], columns=USES + ["총합계"])

    g = agg.groupby("시공업체").agg(전수=("계량기번호", "count"), 사용량=(col_use, "sum"))
    tot = g["사용량"].sum()
    cand = g[(g["전수"] >= MIN_CNT) & (g["사용량"] >= MIN_USE)].sort_values("사용량", ascending=False)
    T2 = cand.reset_index().rename(columns={"사용량": "연사용예정량(㎥)"})
    T2.insert(0, "순위", range(1, len(T2) + 1))
    T2 = pd.concat([T2, pd.DataFrame([["소계", "", cand["전수"].sum(), cand["사용량"].sum()]], columns=T2.columns)],
                   ignore_index=True)
    R["T2"] = T2
    R["sub_note"] = f"{cand['사용량'].sum():,.0f}㎥ / 전체 {tot:,.0f}㎥ = {pct(cand['사용량'].sum(), tot)}"
    R["tot_incl"] = df[df[col_agg] == 1][col_use].sum()
    R["n_cand"] = len(cand)

    rows = [[f, *EVAL[f], sum(EVAL[f][:3]) - EVAL[f][3]] for f in cand.index if f in EVAL]
    T3 = pd.DataFrame(rows, columns=["시공업체", "경영일반(5)", "수요개발관리(50)", "품질관리(45)", "감점", "총점"])
    T3["순위"] = T3["총점"].rank(method="min", ascending=False).astype(int)
    T3["_u"] = T3["시공업체"].map(cand["사용량"])
    T3 = T3.sort_values(["순위", "_u"], ascending=[True, False])[
        ["순위", "시공업체", "경영일반(5)", "수요개발관리(50)", "품질관리(45)", "감점", "총점"]]
    R["T3"] = T3
    R["T3b"] = pd.DataFrame(
        [[f, f"{q[0]} / {q[1]}", pct(q[0], q[1]), f"{q[2]} / {q[3]}", pct(q[2], q[3])]
         for f, q in QUAL.items() if f in cand.index],
        columns=["시공업체", "부적합 건수/대상수", "부적합 비율", "이관 건수/대상수", "이관율"])
    top = T3.iloc[0]
    winner = top["시공업체"] if top["총점"] >= AWARD_MIN and (T3["순위"] == 1).sum() == 1 else None
    R["winner"], R["top_score"] = winner, int(top["총점"])

    biz = agg[agg["용도"] == "영업용"].groupby("시공업체").agg(전수=("계량기번호", "count"), 사용량=(col_use, "sum"))
    biz = biz.sort_values("사용량", ascending=False)
    special = next((f for f in biz.index if f in cand.index and f != winner), None)
    R["special"] = special

    def detail(firm):
        d = agg[agg["시공업체"] == firm]
        rows = []
        for u in USES:
            x = d[d["용도"] == u]
            if len(x):
                rows.append([firm if not rows else "", u, len(x), x[col_use].sum()])
        rows.append(["", "소계", len(d), d[col_use].sum()])
        return pd.DataFrame(rows, columns=["시공업체", "용도", "전수", "사용량(㎥)"])

    def tops(firm, use, n=3):
        x = agg[(agg["시공업체"] == firm) & (agg["용도"] == use)]
        y = x.groupby("고객명").agg(전수=("계량기번호", "count"), 사용량=(col_use, "sum")) \
            .sort_values("사용량", ascending=False).head(n)
        return "; ".join(f"{k} ({int(r.전수)}전, {r.사용량:,.0f}㎥)" for k, r in y.iterrows())

    R["detail"] = {f: (detail(f), {u: tops(f, u) for u in ["산업용", "업무용", "영업용"]})
                   for f in (winner, special) if f}
    rows = []
    for i, (f, r) in enumerate(biz.head(10).iterrows(), 1):
        note = "우수업체" if f == winner else ("선정" if f == special else ("" if f in cand.index else "선정 기준 미달"))
        rows.append([i, f, r["사용량"], int(r["전수"]), note])
    R["T5"] = pd.DataFrame(rows, columns=["순위", "시공업체", "영업용 사용량(㎥)", "영업용 전수", "비고"])
    R["reg"] = reg_count
    return R


def make_docx(R):
    d = Document()
    for s in d.sections:
        s.left_margin = s.right_margin = Cm(2); s.top_margin = s.bottom_margin = Cm(2)
    stl = d.styles["Normal"]; stl.font.name = "맑은 고딕"; stl.font.size = Pt(10)
    stl.element.rPr.rFonts.set(qn("w:eastAsia"), "맑은 고딕")

    def H(t, lv=1):
        h = d.add_heading(t, lv)
        for r in h.runs:
            r.font.name = "맑은 고딕"; r._element.rPr.rFonts.set(qn("w:eastAsia"), "맑은 고딕")

    def P(t, bold=False): d.add_paragraph().add_run(t).bold = bold
    def B(t): d.add_paragraph(t, style="List Bullet")

    def T(df_, idx=False):
        df_ = df_.reset_index() if idx else df_
        t = d.add_table(rows=len(df_) + 1, cols=len(df_.columns)); t.style = "Table Grid"
        for j, c in enumerate(df_.columns):
            cell = t.cell(0, j); cell.text = ""
            r = cell.paragraphs[0].add_run(str(c)); r.bold = True; r.font.size = Pt(9)
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for i, row in enumerate(df_.itertuples(index=False), 1):
            for j, v in enumerate(row):
                cell = t.cell(i, j); cell.text = ""
                s = f"{v:,.0f}" if isinstance(v, (int, float)) and not isinstance(v, bool) and j >= 2 else str(v)
                r = cell.paragraphs[0].add_run(s); r.font.size = Pt(9)
                if j >= 2: cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        d.add_paragraph()

    n_all, n_one = R["n_all"], R["n_one"]
    d.add_heading("시공업체 평가 결과 보고 (2026년 시공분)", 0)
    H("Ⅰ 2026년 시공현황 (2025.12 ~ 2026.11)")
    P(f"시공실적(전수) 총 {n_all:,}건"); T(R["T1"], True)
    P(f"시공업체 현황(1종): 등록업체수 {R['reg']}, 시공실적 有 업체 {R['firms_with']}")
    P(f"가스시설시공사(제1종) 시공실적 : {n_one:,}건 ({pct(n_one, n_all)})"); T(R["T1b"], True)
    H("Ⅱ 시공업체 평가 대상")
    B(f"시공실적 {MIN_CNT}전 이상, 연 사용예정량 {MIN_USE:,}㎥ 이상 가스시설공사(제1종) 업체 (아파트·수송용 제외)")
    B(f"시공실적 있는 {R['firms_with']}개 업체 중 {R['n_cand']}개 업체 평가 대상 선정")
    T(R["T2"]); P("소계 비율: " + R["sub_note"])
    H("Ⅲ 시공업체 평가 결과"); T(R["T3"]); T(R["T3b"])
    if R["winner"]:
        B(f"상위 1개 업체(배점 {AWARD_MIN}점 이상) 연말 우수 시공업체 시상 가능 → {R['winner']} {R['top_score']}점")
    H("Ⅳ 포상 계획")
    B(f"우수업체 : {R['winner']}"); B(f"특별포상 : {R['special']} (영업용 최상위, 우수업체 제외)")
    for lab, f in (("우수업체", R["winner"]), ("특별포상", R["special"])):
        if f:
            P(f"◇ {lab} : {f}", True); T(R["detail"][f][0])
            for u, txt in R["detail"][f][1].items(): B(f"{u} : {txt}")
    H("Ⅴ 별 첨"); P("영업용 신규 수요 확대 공헌 업체 표창", True); T(R["T5"])
    buf = io.BytesIO(); d.save(buf); return buf.getvalue()


def make_xlsx(R):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        R["T1"].to_excel(w, sheet_name="Ⅰ_용도별"); R["T1b"].to_excel(w, sheet_name="Ⅰ_1종")
        R["T2"].to_excel(w, sheet_name="Ⅱ_평가대상", index=False)
        R["T3"].to_excel(w, sheet_name="Ⅲ_평가결과", index=False)
        R["T3b"].to_excel(w, sheet_name="Ⅲ_품질세부", index=False)
        for i, (f, (dt, _)) in enumerate(R["detail"].items(), 1):
            dt.to_excel(w, sheet_name=f"Ⅳ_{i}_{f[:8]}", index=False)
        R["T5"].to_excel(w, sheet_name="Ⅴ_영업용top10", index=False)
    return buf.getvalue()


# ───────────────────────── 화면 ─────────────────────────
st.title("시공업체 평가 결과 보고 (2026년 시공분)")
up = st.file_uploader("우수 시공업체 포상 엑셀 (작업1_raw 시트 포함)", type=["xlsx"])
data = None
if up is not None:
    data = up.getvalue()
else:  # 저장소 안에 파일이 있으면 자동 사용
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [p for p in glob.glob(os.path.join(here, "*.xlsx")) if "포상" in os.path.basename(p)]
    if cands:
        with open(sorted(cands)[0], "rb") as fh:
            data = fh.read()
        st.caption(f"저장소 파일 사용: {os.path.basename(sorted(cands)[0])}")
if data is None:
    st.info("엑셀 파일을 업로드해 주세요. (시트 이름: 작업1_raw)")
    st.stop()

reg = st.sidebar.number_input("1종 등록업체수 (수기 입력)", value=247, step=1)
try:
    R = build(load_raw(data), reg)
except Exception as e:
    st.error(f"데이터를 읽지 못했습니다: {e}")
    st.stop()

c1, c2 = st.columns(2)
c1.download_button("📄 워드 보고서 다운로드", make_docx(R), "시공업체 평가 결과 보고 2026년 시공분.docx")
c2.download_button("📊 집계표 엑셀 다운로드", make_xlsx(R), "보고서_집계표_2026.xlsx")

st.header("Ⅰ 시공현황")
st.write(f"시공실적 총 {R['n_all']:,}건 / 1종 {R['n_one']:,}건 ({pct(R['n_one'], R['n_all'])}) / 시공실적 有 업체 {R['firms_with']}")
st.dataframe(R["T1"].astype(str)); st.dataframe(R["T1b"])
st.header("Ⅱ 평가 대상")
st.dataframe(R["T2"].astype(str), hide_index=True)
st.caption(f"소계 비율: {R['sub_note']} (수송용 포함 시 전체 {R['tot_incl']:,.0f}㎥)")
st.header("Ⅲ 평가 결과")
st.dataframe(R["T3"], hide_index=True); st.dataframe(R["T3b"], hide_index=True)
st.header("Ⅳ 포상 계획")
st.write(f"우수업체: **{R['winner']}** / 특별포상: **{R['special']}**")
for f, (dt, tp) in R["detail"].items():
    st.subheader(f); st.dataframe(dt, hide_index=True)
    for u, txt in tp.items(): st.write(f"- {u} : {txt}")
st.header("Ⅴ 별첨 (영업용 상위 10)")
st.dataframe(R["T5"], hide_index=True)
