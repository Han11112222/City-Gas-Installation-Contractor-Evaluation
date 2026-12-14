# app.py ─ City Gas Installation Contractor Evaluation (2026 업데이트판)
# - 탭1: 연도별 포상 기준 충족 현황 (연도 선택)
# - 탭2: 업체별 순위
# - 탭3: 용도별 분석
# - 탭4: 업체별 용도 분석
# - 탭5: 특별포상 (산업용·영업용·업무용 별도 실적 + 1위 노력 분석)  ★ 신규
# - 탭6: 최종분석 (종합점수 입력표 + 포상 표시)
# - 탭7: 연간분석 (연도별 포상대상/용도패턴/업체별 추이)
#
# 2026년 변경 로직
#  1) 당해연도 = 전년 12월 ~ 당해 11월 (공급승인일자 기준)
#  2) 시공실적 10전 이상 / 연사용예정량 100,000 m³ 이상 / 공동주택 제외 / 가스시공업 제1종
#  3) 자체업종명 연립주택·다세대주택 → 용도 단독주택
#  4) [주택용] 주택형태별 3년치('23~'25) 평균 전당사용량(취사+난방, m³/월) × 12 일괄 적용
#     - 단독주택(연립·다세대·단독) / 원룸(다가구·다중) / 아파트
#  5) [기타용도] 기록된 월의 평균 × 12 = 연간 사용량
#  6) 기존주택 개발수 = 기존공급관 인정(공급승인일 − 분석시행_최초공급승인일 ≥ 365일, 최초일 없으면 1)
#  7) 수송용(CNG 충전소 등) 연사용예정량은 제외하고 집계 (화면 상단 체크박스, 기본값 = 제외)
#     - 2026년: 유성산업개발 동명충전소 1개소(약 560만㎥)가 순위를 좌우해 제외 → 1위 (주)대경지엔에스
#  8) 최종분석: 팀별평가표 최종 점수(2025·2026) 내장, 총점 1위 & 70점 이상 = 우수업체,
#     영업용 순위에서 우수업체를 제외한 최상위(포상 기준 충족 업체) = 특별포상

from datetime import date
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# --------------------------------------------------
# 기본 설정
# --------------------------------------------------
st.set_page_config(
    page_title="도시가스 신규계량기 사용량 기반 우수 시공업체 평가",
    layout="wide",
)

# --------------------------------------------------
# 디자인 (카드형 KPI, 차트 공통 스타일)
# --------------------------------------------------
PALETTE = ["#1D4EB5", "#FFB300", "#16A394", "#E5604D", "#8A63D2", "#5B6B8C"]

st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1400px;}
h1 {font-weight: 800 !important; letter-spacing: -0.5px;}
h2, h3, h4 {font-weight: 700 !important; letter-spacing: -0.3px;}
button[data-baseweb="tab"] {font-weight: 600; padding: 10px 14px;}
.hero {background: linear-gradient(135deg, #1D4EB5 0%, #3B73E0 100%); color: #fff; border-radius: 20px;
       padding: 26px 30px; margin: 4px 0 18px 0; box-shadow: 0 8px 24px rgba(29,78,181,.18);}
.hero h1 {color: #fff !important; font-size: 1.9rem; margin: 0 0 6px 0; padding: 0;}
.hero p {margin: 0; opacity: .88; font-size: .95rem;}
.pills {margin-top: 14px; display: flex; flex-wrap: wrap; gap: 8px;}
.pill {background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28); border-radius: 999px;
       padding: 5px 13px; font-size: .82rem; color: #fff;}
.kpi-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px; margin: 0 0 8px 0;}
.kpi {background: #F1F4FB; border-radius: 16px; padding: 14px 18px; color: #1F2A44;
      border: 1px solid #E3E9F6; transition: transform .18s ease, box-shadow .18s ease;}
.kpi {position: relative; z-index: 1; transform-origin: center center;}
.kpi:hover {transform: scale(1.3); z-index: 50; box-shadow: 0 14px 32px rgba(31,42,68,.22);}
.kpi .lb {font-size: .84rem; opacity: .75; margin-bottom: 6px;}
.kpi .vl {white-space: nowrap; font-size: clamp(1.6rem, 2.15vw, 2.22rem); font-weight: 800; line-height: 1.15; letter-spacing: -0.5px;}
.kpi .vl.txt {white-space: normal; font-size: clamp(1.1rem, 1.55vw, 1.5rem); padding: 2px 0; word-break: keep-all;}
.kpi .vl small {font-size: 1.14rem; font-weight: 600; margin-left: 3px; opacity: .8;}
.kpi .sb {display: inline-block; margin-top: 10px; font-size: .78rem; padding: 3px 10px; border-radius: 999px;
          background: rgba(29,78,181,.10); color: #1D4EB5;}
.kpi.primary {background: linear-gradient(135deg, #1D4EB5, #2F63D0); color: #fff; border: none;}
.kpi.primary .sb {background: rgba(255,255,255,.2); color: #fff;}
.kpi.gold {background: #FFF6DD; border-color: #FFE3A0;}
.kpi.gold .sb {background: rgba(255,179,0,.2); color: #9A6A00;}
.kpi.green {background: #E9F8F5; border-color: #C5EDE6;}
.kpi.green .sb {background: rgba(22,163,148,.15); color: #0E7A6E;}
.kpi .cmp {margin-top: 10px; padding-top: 9px; border-top: 1px dashed rgba(31,42,68,.18); font-size: .8rem;
           display: flex; flex-direction: column; gap: 3px;}
.kpi.primary .cmp {border-top-color: rgba(255,255,255,.35);}
.kpi .cmp .pv {opacity: .8;}
.kpi .cmp .up {font-weight: 700; color: #0E7A6E;}
.kpi .cmp .dn {font-weight: 700; color: #D6453B;}
.kpi .cmp .eq {font-weight: 700; opacity: .7;}
.kpi.primary .cmp .up, .kpi.primary .cmp .dn, .kpi.primary .cmp .eq {color: #fff;}
.rank-table {width: 100%; border-collapse: collapse; font-size: .92rem; margin: 6px 0 4px 0;}
.rank-table th {background: #E4E7EC; color: #1F2A44; font-weight: 700; padding: 10px 12px; text-align: center;
                border-bottom: 1px solid #CBD2DC;}
.rank-table td {padding: 9px 12px; text-align: right; border-bottom: 1px solid #EEF0F4; color: #1F2A44;}
.rank-table td.l {text-align: left;}
.rank-table td.c {text-align: center;}
.rank-table tr.first td {background: #FFD700; font-weight: 700;}
.rank-table tr.special td {background: #FFF6CC; font-weight: 600;}
.section-title {font-size: 1.15rem; font-weight: 700; margin: 22px 0 6px 0;}
</style>
""", unsafe_allow_html=True)


def delta_html(cur, prev, unit="", pct=True):
    """전년 대비 증감 표시 (▲ 증가 / ▼ 감소)"""
    if prev is None or cur is None:
        return ""
    d = cur - prev
    if abs(d) < 1e-9:
        return "<span class='eq'>― 동일</span>"
    cls, arrow = ("up", "▲") if d > 0 else ("dn", "▼")
    p = f" ({d / prev * 100:+.1f}%)" if pct and prev else ""
    return f"<span class='{cls}'>{arrow} {abs(d):,.0f}{unit}{p}</span>"


def kpi_row(cards):
    """cards: [{label, value, unit, sub, tone, prev_label, prev_value, delta}] → 박스형 KPI (prev_* 가 있으면 전년 비교 줄 표시)"""
    html = ['<div class="kpi-grid">']
    for c in cards:
        unit = f"<small>{c['unit']}</small>" if c.get("unit") else ""
        sub = f"<div class='sb'>{c['sub']}</div>" if c.get("sub") else ""
        cmp_ = ""
        if c.get("prev_value") is not None:
            cmp_ = (f"<div class='cmp'><span class='pv'>{c.get('prev_label', '전년')} {c['prev_value']}</span>"
                    f"{c.get('delta', '')}</div>")
        txt = "" if str(c["value"]).replace(",", "").replace(".", "").isdigit() else " txt"
        html.append(f"<div class='kpi {c.get('tone', '')}'><div class='lb'>{c['label']}</div>"
                    f"<div class='vl{txt}'>{c['value']}{unit}</div>{sub}{cmp_}</div>")
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def rank_table(df: pd.DataFrame, left_cols=("시공업체",), center_cols=("순위",)):
    """헤더 회색 / 1위 행만 노란색인 순위표(HTML)"""
    import html as _h
    head = "".join(f"<th>{_h.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        tds = []
        for c, v in zip(df.columns, r):
            cls = "l" if c in left_cols else ("c" if c in center_cols else "")
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                v = f"{v:,.0f}"
            tds.append(f"<td class='{cls}'>{_h.escape(str(v))}</td>")
        _note = str(dict(zip(df.columns, r)).get("비고", ""))
        _cls = "first" if i == 0 else ("special" if "특별상" in _note else "")
        rows.append(f"<tr class='{_cls}'>{''.join(tds)}</tr>")
    st.markdown(f"<table class='rank-table'><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>",
                unsafe_allow_html=True)


def style_fig(fig):
    fig.update_layout(template="plotly_white", colorway=PALETTE, font=dict(family="Pretendard, Noto Sans KR, sans-serif", size=13),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", hoverlabel=dict(font_size=13),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    fig.update_xaxes(showgrid=False, linecolor="#D5DCEB")
    fig.update_yaxes(gridcolor="#E9EDF6", zeroline=False)
    try:
        fig.update_traces(marker_cornerradius=6, selector=dict(type="bar"))
    except Exception:
        pass
    return fig


def show_fig(fig):
    st.plotly_chart(style_fig(fig), width="stretch")


BASE_DIR = Path(__file__).parent

# 연도별 파일 (연도 = 해당 연도 11월까지의 실적 파일, 없는 연도는 자동으로 건너뜀)
YEARLY_FILES = {
    2023: BASE_DIR / "20231205-수요개발_신규공급계량기사용량현황.xlsx",
    2024: BASE_DIR / "20241206-수요개발_신규공급계량기사용량현황.xlsx",
    2025: BASE_DIR / "20251204-수요개발_신규계량기사용량현황.xlsx",
    2026: BASE_DIR / "20261207-수요개발_신규계량기사용량현황.xlsx",
}

# 주택형태별 3년치('23~'25) 평균 전당사용량 - 취사+난방 (m³/월)  ※ 작년 파일 사진 값
HOUSE_MONTHLY_AVG = {"아파트": 48.91, "단독주택": 52.68, "원룸": 36.17}
HOUSE_COOK_ONLY = {"아파트": 4.19, "단독주택": 5.16, "원룸": 4.46}   # 참고용(미사용)
ANNUAL_MONTHS = 12
WONROOM_NAMES = ["다가구주택", "다중주택"]

# 포상 기준
MIN_METERS = 10
MIN_ANNUAL = 100_000
SPECIAL_USES = ["영업용", "업무용", "산업용"]
EXCLUDE_USES = ["수송용"]          # 연사용예정량 집계에서 제외하는 용도 (체크박스로 해제 가능)
AWARD_MIN_SCORE = 70               # 우수업체 시상 가능 기준 점수(배점 70점 이상)

# 팀별평가표 최종 점수 (경영일반, 수요개발관리, 품질관리, 감점)  ※ 평가표 「종합」시트 값
EVAL_FINAL = {
    2025: [
        ("보민에너지(주)", 3, 34, 41, 0), ("(주)대경지엔에스", 3, 18, 45, 0), ("주식회사 유성산업개발", 3, 26, 37, 0),
        ("(주)영화이엔지", 4, 14, 43, 0), ("디에스이앤씨(주)", 5, 34, 16, 0), ("주식회사삼주이엔지", 4, 16, 30, 0),
        ("(주)신한설비", 4, 18, 17, 0), ("동우에너지주식회사", 2, 14, 23, 0), ("금강에너지 주식회사", 2, 14, 23, 0),
    ],
    2026: [   # 수송용 제외 기준 대상 7개 업체
        ("(주)대경지엔에스", 3, 26, 45, 0), ("보민에너지(주)", 4, 24, 37, 0), ("금강에너지 주식회사", 2, 26, 37, 0),
        ("(주)삼우", 4, 38, 23, 0), ("디에스이앤씨(주)", 5, 14, 16, 0), ("(주)대영이엔에스", 4, 16, 30, 0),
        ("주식회사삼주이엔지", 5, 16, 37, 0),
    ],
}

GRADE_BINS = [(0, 4, "소형(4등급 이하)"), (6, 6, "중소형(6등급)"), (10, 10, "중형(10등급)"),
              (16, 16, "중대형(16등급)"), (25, 10**6, "대형(25등급 이상)")]

# --------------------------------------------------
# 유틸 함수
# --------------------------------------------------
def fmt_int(x: float) -> str:
    return f"{int(round(x)):,}"


def get_month_cols(df: pd.DataFrame) -> List:
    return [c for c in df.columns if isinstance(c, (int, np.integer))]


def center_style(df: pd.DataFrame, highlight_fn=None):
    styler = df.style
    if highlight_fn is not None:
        styler = styler.apply(highlight_fn, axis=1)
    styler = styler.set_properties(**{"text-align": "center"})
    styler = styler.set_table_styles([{"selector": "th", "props": [("text-align", "center")]}])
    return styler


def num_cfg(label: str, suffix: str = ""):
    """천단위 구분 숫자 컬럼 설정"""
    return st.column_config.NumberColumn(label, format="localized" if not suffix else f"%d {suffix}")


def fix_shifted_rows(df: pd.DataFrame) -> pd.DataFrame:
    """주소에 쉼표가 있어 우측으로 1칸씩 밀린 행(업종 열이 'Y')을 바로잡는다."""
    if "업종" not in df.columns:
        return df
    df = df.copy()
    bad = df.index[df["업종"].astype(str) == "Y"]
    cols = df.columns.tolist()
    for i in bad:
        vals = df.loc[i].tolist()
        new = vals[:3] + [f"{vals[3]} {vals[4]}"] + vals[5:] + [np.nan]
        new = new[: len(cols)]
        for c, v in zip(cols, new):
            df.at[i, c] = v
    return df


def to_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str.replace(r"\.0$", "", regex=True), format="%Y%m%d", errors="coerce")


def house_type(row_use: str, row_name: str) -> str:
    if row_use == "공동주택":
        return "아파트"
    if row_use == "단독주택":
        return "원룸" if row_name in WONROOM_NAMES else "단독주택"
    return "기타용도"


# --------------------------------------------------
# 데이터 전처리
# --------------------------------------------------
@st.cache_data
def load_raw(path) -> pd.DataFrame:
    # 작업용 포상 파일처럼 '작업1_raw' 시트가 있으면 그 시트를, 없으면 첫 시트를 읽음
    xl = pd.ExcelFile(path)
    sheet = "작업1_raw" if "작업1_raw" in xl.sheet_names else xl.sheet_names[0]
    df = xl.parse(sheet)
    df.columns = [str(c).replace("\n", " ") if isinstance(c, str) else c for c in df.columns]
    return df


def resolve_path(year: int, path: Path):
    """연도 파일 경로 확인. 지정한 파일이 없으면 폴더에서 '{연도}'와 '포상'이 들어간 엑셀(작업용 파일)을 찾음"""
    if path.exists():
        return path
    for p in sorted(BASE_DIR.glob("*.xlsx")):
        if str(year) in p.name and "포상" in p.name:
            return p
    return None


def preprocess(df_raw: pd.DataFrame, year: int = None, include_apt: bool = False, exclude_transport: bool = True):
    df = fix_shifted_rows(df_raw)
    month_cols = get_month_cols(df)

    # 1종 업체 / 사용여부
    if "업종" in df.columns:
        df = df[df["업종"] == "가스시공업 제1종"].copy()
    if "사용여부" in df.columns:
        df = df[df["사용여부"] == "Y"].copy()

    # 연립·다세대 → 단독주택
    if "자체업종명" in df.columns and "용도" in df.columns:
        df.loc[df["자체업종명"].isin(["연립주택", "다세대주택"]), "용도"] = "단독주택"

    # 당해연도 기간(전년 12월 ~ 당해 11월) 필터
    df["공급승인일"] = to_date(df["공급승인일자"]) if "공급승인일자" in df.columns else pd.NaT
    if year is not None:
        start, end = pd.Timestamp(year - 1, 12, 1), pd.Timestamp(year, 11, 30)
        df = df[df["공급승인일"].isna() | ((df["공급승인일"] >= start) & (df["공급승인일"] <= end))].copy()

    # 공동주택 제외
    if not include_apt and "용도" in df.columns:
        df = df[df["용도"] != "공동주택"].copy()
    # 수송용(충전소 등) 제외
    if exclude_transport and "용도" in df.columns:
        df = df[~df["용도"].isin(EXCLUDE_USES)].copy()

    if "시공업체" not in df.columns:
        df["시공업체"] = "미상"
    if "계량기번호" not in df.columns:
        df["계량기번호"] = df.index.astype(str)

    # 주택형태 / 연간 사용량 추정
    df["주택형태"] = [house_type(u, n) for u, n in zip(df["용도"], df.get("자체업종명", pd.Series("", index=df.index)))]
    usage = df[month_cols].apply(pd.to_numeric, errors="coerce") if month_cols else pd.DataFrame(index=df.index)
    rec_mean = usage.mean(axis=1) if month_cols else pd.Series(np.nan, index=df.index)   # 기록된 월 평균(0 포함)
    house_rate = df["주택형태"].map(HOUSE_MONTHLY_AVG)
    df["연간사용량_추정"] = np.where(df["주택형태"].isin(HOUSE_MONTHLY_AVG), house_rate * ANNUAL_MONTHS,
                                  rec_mean.fillna(0.0) * ANNUAL_MONTHS)
    df["대분류"] = np.where(df["용도"] == "단독주택", "가정용(단독주택)", "가정용외")

    # 기존공급관 인정(기존주택 개발)
    if "분석시행_최초공급승인일자" in df.columns:
        first = to_date(df["분석시행_최초공급승인일자"])
        gap = (df["공급승인일"] - first).dt.days
        df["기존주택"] = np.where(first.isna(), 1, (gap >= 365).astype(int))
    else:
        df["기존주택"] = 0

    agg = df.groupby("시공업체").agg(
        신규계량기수=("계량기번호", "nunique"),
        연간사용량합계=("연간사용량_추정", "sum"),
        기존주택개발수=("기존주택", "sum"),
    )
    agg["계량기당_평균연간사용량"] = agg["연간사용량합계"] / agg["신규계량기수"]

    eligible = agg[(agg["신규계량기수"] >= MIN_METERS) & (agg["연간사용량합계"] >= MIN_ANNUAL)].copy()
    eligible = eligible.sort_values("연간사용량합계", ascending=False)
    eligible["순위"] = np.arange(1, len(eligible) + 1)

    usage_by_type = (
        df.groupby(["시공업체", "용도"])
        .agg(연간사용량_추정=("연간사용량_추정", "sum"), 전수=("계량기번호", "nunique"))
        .reset_index()
    )
    df_nonres = df[(df["용도"] != "단독주택") & (df["용도"] != "공동주택")].copy()
    usage_by_type_nonres = (
        df_nonres.groupby(["시공업체", "용도"])
        .agg(연간사용량_추정=("연간사용량_추정", "sum"), 전수=("계량기번호", "nunique"))
        .reset_index()
    )
    return df, agg, eligible, usage_by_type, usage_by_type_nonres, month_cols


@st.cache_data
def count_firms_with_work(df_raw: pd.DataFrame, year: int, exclude_transport: bool = True) -> int:
    """시공실적이 있는 1종 업체 수 (공동주택 포함) - 보고서의 '시공실적 有 업체'와 같은 기준"""
    return int(preprocess(df_raw, year=year, include_apt=True, exclude_transport=exclude_transport)[1].shape[0])


@st.cache_data
def load_yearly_dataset(exclude_transport: bool = True):
    data_by_year, years = {}, []
    for year, path0 in YEARLY_FILES.items():
        path = resolve_path(year, path0)
        if path is not None:
            df_proc, agg_all, eligible, ubt, ubt_nr, _ = preprocess(load_raw(path), year=year, exclude_transport=exclude_transport)
            data_by_year[year] = {
                "df_proc": df_proc, "agg_all": agg_all, "eligible": eligible,
                "usage_by_type": ubt, "usage_by_type_nonres": ubt_nr, "raw": load_raw(path),
            }
            years.append(year)
    return data_by_year, sorted(years)


# --------------------------------------------------
# 특별포상(산업·영업·업무) 분석 함수
# --------------------------------------------------
def special_rank(df: pd.DataFrame, use: str) -> pd.DataFrame:
    d = df[df["용도"] == use]
    r = d.groupby("시공업체").agg(전수=("계량기번호", "nunique"), 연간사용량=("연간사용량_추정", "sum")).reset_index()
    r["전당 평균(m³/전)"] = r["연간사용량"] / r["전수"]
    r = r.sort_values("연간사용량", ascending=False).reset_index(drop=True)
    r["순위"] = np.arange(1, len(r) + 1)
    r["용도 내 점유율"] = r["연간사용량"] / r["연간사용량"].sum() if r["연간사용량"].sum() > 0 else 0
    return r


# 고객명에 들어간 키워드로 프랜차이즈 브랜드 분류 (필요하면 키워드 추가/수정)
FRANCHISE_BRANDS = {
    "버거킹": ["버거킹", "비케이알"], "엽기떡볶이": ["엽기떡"], "산더미 미성돼지국밥": ["산더미"],
    "방촌원조국수": ["방촌원조"], "BBQ": ["비비큐", "BBQ"], "노브랜드버거": ["노브랜드"],
    "파파존스": ["파파존스"], "두찜": ["두찜"], "도도찜닭": ["도도찜닭"], "호식이두마리치킨": ["호식이"],
    "부어치킨": ["부어치킨"], "참좋은김밥천국": ["김밥천국"], "한솥도시락": ["한솥"],
    "고순이감자탕": ["고순이"], "현풍닭칼국수": ["현풍닭칼국수"], "치몬치킨": ["치몬치킨"], "뜨돈": ["뜨돈"],
}


def franchise_analysis(mine: pd.DataFrame, brands: dict) -> pd.DataFrame:
    """업체의 해당 용도 고객을 브랜드별로 집계 (전수·사용량·매장명)"""
    rows = []
    name = mine["고객명"].astype(str)
    for brand, kws in brands.items():
        m = name.apply(lambda x: any(k.lower() in x.lower() for k in kws))
        if m.any():
            sub = mine[m]
            rows.append({"브랜드": brand, "전수": sub["계량기번호"].nunique(),
                         "연간사용량(m³)": sub["연간사용량_추정"].sum(),
                         "매장": ", ".join(sub["고객명"].astype(str).unique())})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["전수", "연간사용량(m³)"], ascending=False).reset_index(drop=True)


def effort_analysis(df: pd.DataFrame, use: str, company: str, year: int):
    """선택 용도에서 해당 업체가 어떤 부분에 노력했는지 분석"""
    all_use = df[df["용도"] == use]
    mine = all_use[all_use["시공업체"] == company].copy()
    out = {"mine": mine}
    tot_use = all_use["연간사용량_추정"].sum()
    rk = special_rank(df, use)
    my_sum, my_n = mine["연간사용량_추정"].sum(), mine["계량기번호"].nunique()
    second = rk[rk["시공업체"] != company]["연간사용량"].max() if len(rk) > 1 else np.nan
    out["kpi"] = {
        "전수": my_n, "사용량": my_sum,
        "점유율": my_sum / tot_use if tot_use else 0,
        "2위대비": my_sum / second if second and not np.isnan(second) else np.nan,
        "전당평균": my_sum / my_n if my_n else 0,
        "기존주택수": int(mine["기존주택"].sum()),
        "기존주택비율": mine["기존주택"].sum() / my_n if my_n else 0,
    }
    # 업종별
    by_kind = mine.groupby("자체업종명").agg(전수=("계량기번호", "nunique"), 사용량=("연간사용량_추정", "sum")).reset_index()
    all_kind = all_use.groupby("자체업종명").agg(전체전수=("계량기번호", "nunique")).reset_index()
    by_kind = by_kind.merge(all_kind, on="자체업종명", how="left")
    by_kind["사용량 비중"] = by_kind["사용량"] / my_sum if my_sum else 0
    by_kind["업종 내 점유율(전수)"] = by_kind["전수"] / by_kind["전체전수"]
    out["kind"] = by_kind.sort_values("사용량", ascending=False)
    # 등급별
    g = pd.to_numeric(mine.get("등급"), errors="coerce")
    rows = []
    for lo, hi, lab in GRADE_BINS:
        m = mine[(g >= lo) & (g <= hi)]
        rows.append({"규모": lab, "전수": m["계량기번호"].nunique(), "사용량": m["연간사용량_추정"].sum()})
    gdf = pd.DataFrame(rows)
    gdf["사용량 비중"] = gdf["사용량"] / my_sum if my_sum else 0
    out["grade"] = gdf
    # 월별 시공
    ym = mine["공급승인일"].dt.to_period("M").astype(str)
    months = pd.period_range(f"{year-1}-12", f"{year}-11", freq="M").astype(str)
    mon = ym.value_counts().reindex(months, fill_value=0).rename_axis("월").reset_index(name="시공 전수")
    mon["누계"] = mon["시공 전수"].cumsum()
    out["month"] = mon
    # 대형 고객 Top5
    cust_cols = [c for c in ["계량기번호", "고객명", "자체업종명", "등급", "연간사용량_추정"] if c in mine.columns]
    out["top"] = mine.sort_values("연간사용량_추정", ascending=False)[cust_cols].head(5)
    # 요약 문장
    sents = []
    k = out["kpi"]
    sents.append(f"① {use} {k['전수']:,}전을 시공해 1종 전체 {use} 사용량의 {k['점유율']*100:.0f}% 차지"
                 + (f", 2위 대비 {k['2위대비']:.1f}배" if not np.isnan(k["2위대비"]) else ""))
    if not out["kind"].empty:
        tk = out["kind"].iloc[0]
        sents.append(f"② 사용량이 가장 큰 업종은 {tk['자체업종명']} ({tk['사용량 비중']*100:.0f}%), 총 {int((out['kind']['전수']>0).sum())}개 업종 개발")
    big = gdf[gdf["규모"].isin(["중대형(16등급)", "대형(25등급 이상)"])]
    sents.append(f"③ 16등급 이상 중대형 고객 {int(big['전수'].sum())}전이 사용량의 {big['사용량 비중'].sum()*100:.0f}% 차지")
    sents.append(f"④ 기존주택 개발 {k['기존주택수']:,}전 ({k['기존주택비율']*100:.0f}%) - 참고 지표")
    sents.append(f"⑤ 월 평균 {k['전수']/12:.1f}전, 최대 월 {int(mon['시공 전수'].max())}전")
    out["sents"] = sents
    return out


# --------------------------------------------------
# 메인 타이틀
# --------------------------------------------------
st.markdown(f"""
<div class="hero">
  <h1>도시가스 신규계량기 사용량 기반 우수 시공업체 평가</h1>
  <p>수요개발 신규계량기 사용량 현황 · 당해연도 = 전년 12월 ~ 당해 11월 · 가스시공업 제1종</p>
  <div class="pills">
    <span class="pill">📏 신규계량기 {MIN_METERS}전 이상</span>
    <span class="pill">🔥 연간사용량 {MIN_ANNUAL:,} m³ 이상</span>
    <span class="pill">🏢 공동주택 제외</span>
    <span class="pill">🏠 주택용 = 형태별 평균 × 12</span>
    <span class="pill">🏭 기타용도 = 기록월 평균 × 12</span>
  </div>
</div>
""", unsafe_allow_html=True)

excl_transport = True   # 수송용(CNG 충전소 등)은 항상 제외하고 집계
data_by_year, years = load_yearly_dataset(excl_transport)

with st.sidebar:
    st.markdown("### ⚙️ 설정")
    uploaded = st.file_uploader("📂 엑셀 파일 업로드", type=["xlsx"],
                                help="없으면 저장소의 기본 파일을 사용합니다. '작업1_raw' 시트가 있으면 그 시트를 읽습니다.")
    year_options = years if years else [date.today().year]
    global_year = st.selectbox("📅 분석 연도 선택", year_options, index=len(year_options) - 1,
                               format_func=lambda x: f"{x}년", key="global_year")
    st.caption("수송용(CNG 충전소)은 제외하고 집계합니다.")

if not years and uploaded is None:
    st.error("연도별 데이터 파일을 찾지 못했습니다. app.py와 같은 폴더에 엑셀 파일을 두거나 왼쪽 메뉴에서 업로드하세요.")
    st.stop()

if uploaded is not None:   # 업로드 파일은 선택한 연도의 데이터로 대체
    _xl = pd.ExcelFile(uploaded)
    up_raw = _xl.parse("작업1_raw" if "작업1_raw" in _xl.sheet_names else _xl.sheet_names[0])
    up_raw.columns = [str(c).replace("\n", " ") if isinstance(c, str) else c for c in up_raw.columns]
    d_, a_, e_, u_, un_, _ = preprocess(up_raw, year=global_year, exclude_transport=excl_transport)
    data_by_year = dict(data_by_year)
    data_by_year[global_year] = {"df_proc": d_, "agg_all": a_, "eligible": e_,
                                 "usage_by_type": u_, "usage_by_type_nonres": un_, "raw": up_raw}
    years = sorted(set(years) | {global_year})

global_info = data_by_year[global_year]
df_proc = global_info["df_proc"]
agg_all = global_info["agg_all"]
eligible = global_info["eligible"]
usage_by_type = global_info["usage_by_type"]
usage_by_type_nonres = global_info["usage_by_type_nonres"]
raw_df_year = global_info["raw"]
month_cols = get_month_cols(df_proc)

total_usage_all = agg_all["연간사용량합계"].sum()
n_work = count_firms_with_work(raw_df_year, global_year, excl_transport)
el_meters = int(eligible["신규계량기수"].sum()) if not eligible.empty else 0
el_usage = eligible["연간사용량합계"].sum() if not eligible.empty else 0

# 전년도 값 (전년 파일이 있을 때만)
prev_year = global_year - 1
pv = None
if prev_year in data_by_year:
    pinfo = data_by_year[prev_year]
    p_el, p_agg = pinfo["eligible"], pinfo["agg_all"]
    pv = {
        "work": count_firms_with_work(pinfo["raw"], prev_year, excl_transport),
        "elig": int(p_el.shape[0]),
        "meters": int(p_agg["신규계량기수"].sum()),
        "usage": float(p_agg["연간사용량합계"].sum()),
        "top": p_el.index[0] if not p_el.empty else "-",
        "top_usage": float(p_el["연간사용량합계"].iloc[0]) if not p_el.empty else 0.0,
    }
meters_now = int(agg_all["신규계량기수"].sum())
top_now = eligible.index[0] if not eligible.empty else "-"
top_usage_now = float(eligible["연간사용량합계"].iloc[0]) if not eligible.empty else 0.0


def cmp_kw(key, cur, unit="", fmt=lambda x: f"{x:,.0f}"):
    if pv is None:
        return {}
    return {"prev_label": f"{prev_year}년", "prev_value": fmt(pv[key]) + (f" {unit}" if unit else ""),
            "delta": delta_html(cur, pv[key], unit)}


kpi_row([
    {"label": "시공실적 有 업체 (1종)", "value": f"{n_work:,}", "unit": "개", "tone": "primary",
     "sub": f"공동주택 제외 {agg_all.shape[0]:,}개", **cmp_kw("work", n_work, "개")},
    {"label": "포상 기준 충족 업체", "value": f"{eligible.shape[0]:,}", "unit": "개", "tone": "gold",
     "sub": f"충족 비율 {eligible.shape[0] / agg_all.shape[0] * 100 if agg_all.shape[0] else 0:.1f}%",
     **cmp_kw("elig", eligible.shape[0], "개")},
    {"label": "신규계량기 (아파트 제외)", "value": f"{meters_now:,}", "unit": "전",
     "sub": f"충족 업체 {el_meters:,}전", **cmp_kw("meters", meters_now, "전")},
    {"label": "추정 연간사용량 합계", "value": fmt_int(total_usage_all), "unit": "m³", "tone": "green",
     "sub": f"충족 업체 {el_usage / total_usage_all * 100 if total_usage_all else 0:.1f}%",
     **cmp_kw("usage", total_usage_all, "m³")},
    {"label": "사용량 1위 (충족 업체)", "value": top_now,
     "sub": f"{fmt_int(top_usage_now)} m³",
     **({"prev_label": f"{prev_year}년", "prev_value": f"{pv['top']}",
         "delta": delta_html(top_usage_now, pv["top_usage"], "m³")} if pv else {})},
])

tab_year_select, tab_special, tab_final, tab_yearly = st.tabs(
    ["📅 연도별 포상 현황", "🏅 특별포상(산업·영업·업무)", "최종분석", "연간분석"]
)

# ==================================================
# 탭1: 연도별 포상 기준 충족 현황
# ==================================================
with tab_year_select:
    selected_year = global_year
    info = data_by_year[selected_year]
    agg_y, elig_y = info["agg_all"], info["eligible"]

    st.markdown(f"#### 🏆 {selected_year}년 포상 기준 충족 업체 리스트")
    st.caption(f"기준: 신규계량기 **{MIN_METERS}전 이상** & 추정 연간사용량 **{MIN_ANNUAL:,} m³ 이상** (공동주택 제외)")

    if elig_y.empty:
        st.info("포상 기준을 만족하는 업체가 없습니다.")
    else:
        elig_disp = elig_y.reset_index().copy()
        elig_disp["순위"] = np.arange(1, len(elig_disp) + 1)
        elig_disp["신규계량기 수(전)"] = elig_disp["신규계량기수"].astype(int)
        elig_disp["추정 연간사용량(m³)"] = elig_disp["연간사용량합계"].astype(float)
        elig_disp["계량기당 평균(m³/전)"] = elig_disp["계량기당_평균연간사용량"].astype(float)
        elig_disp["기존주택 개발수(전)"] = elig_disp["기존주택개발수"].astype(int)

        # 비고: 1위 = 1위 포상 / 영업용 1위(1위 업체 제외, 기준 충족 업체) = 특별상 포상
        elig_disp["비고"] = ""
        elig_disp.loc[elig_disp["순위"] == 1, "비고"] = "1위 포상"
        _sp = special_rank(info["df_proc"], "영업용")
        _first = elig_disp.loc[elig_disp["순위"] == 1, "시공업체"].tolist()
        _cand = _sp[_sp["시공업체"].isin(elig_disp["시공업체"]) & ~_sp["시공업체"].isin(_first)]
        if not _cand.empty:
            elig_disp.loc[elig_disp["시공업체"] == _cand["시공업체"].iloc[0], "비고"] = "특별상 포상 (영업용 1위)"

        disp_cols = ["순위", "시공업체", "신규계량기 수(전)", "추정 연간사용량(m³)", "계량기당 평균(m³/전)", "기존주택 개발수(전)", "비고"]
        rank_table(elig_disp[disp_cols], left_cols=("시공업체", "비고"))
        st.caption("진한 노란색 = 1위 / 연한 노란색 = 특별상")

        st.markdown("---")
        st.markdown(f"#### 📊 {selected_year}년 포상 기준 충족 업체 사용량 비교")
        elig_disp["구분"] = np.where(elig_disp["순위"] == 1, "1위", "기준 충족")
        fig = px.bar(elig_disp, x="시공업체", y="추정 연간사용량(m³)", text="추정 연간사용량(m³)", color="구분",
                     color_discrete_map={"1위": "#FFB300", "기준 충족": "#1D4EB5"})
        fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig.add_hline(y=MIN_ANNUAL, line_dash="dot", line_color="#E5604D",
                      annotation_text=f"기준 {MIN_ANNUAL:,} m³", annotation_position="top left")
        fig.update_layout(xaxis_title="", yaxis_title="추정 연간사용량(m³)", margin=dict(l=10, r=10, t=40, b=10))
        show_fig(fig)

    st.markdown("#### 🎯 포상 기준 위치 (전체 업체)")
    sc_opts = [f"{y}년" for y in years] + (["▶ 연도별 변화"] if len(years) > 1 else [])
    sc_pick = st.radio("연도", sc_opts, index=years.index(selected_year), horizontal=True,
                       key="sc_year_pick", label_visibility="collapsed")
    frames = []
    for y in years:
        t = data_by_year[y]["agg_all"].reset_index()[["시공업체", "신규계량기수", "연간사용량합계"]].copy()
        t["연도"] = f"{y}년"
        frames.append(t)
    sc_all = pd.concat(frames, ignore_index=True)
    sc_all = sc_all[(sc_all["신규계량기수"] > 0) & (sc_all["연간사용량합계"] > 0)].copy()
    sc_all["구분"] = np.where((sc_all["신규계량기수"] >= MIN_METERS) & (sc_all["연간사용량합계"] >= MIN_ANNUAL),
                            "기준 충족", "기준 미달")
    sc_all["연간사용량(m³)"] = sc_all["연간사용량합계"].astype(float)
    cmap = {"기준 충족": "#FFB300", "기준 미달": "#9AA7C2"}
    rng_x = [0.7, float(sc_all["신규계량기수"].max()) * 1.5]            # px 로그축 range는 실제 값 단위
    rng_y = [float(sc_all["연간사용량(m³)"].min()) * 0.6, float(sc_all["연간사용량(m³)"].max()) * 1.6]
    if sc_pick.startswith("▶"):
        sc_all = sc_all.sort_values("연도")
        fig_sc = px.scatter(sc_all, x="신규계량기수", y="연간사용량(m³)", color="구분", hover_name="시공업체",
                            animation_frame="연도", animation_group="시공업체", color_discrete_map=cmap,
                            log_x=True, log_y=True, labels={"신규계량기수": "신규계량기 수(전, 로그)"},
                            range_x=rng_x, range_y=rng_y)
    else:
        yr = sc_pick
        fig_sc = px.scatter(sc_all[sc_all["연도"] == yr], x="신규계량기수", y="연간사용량(m³)", color="구분",
                            hover_name="시공업체", color_discrete_map=cmap, log_x=True, log_y=True,
                            labels={"신규계량기수": "신규계량기 수(전, 로그)"}, range_x=rng_x, range_y=rng_y,
                            title=f"{yr} 포상 기준 위치")
    fig_sc.update_traces(marker=dict(size=11, line=dict(width=1, color="white")))
    fig_sc.add_vline(x=MIN_METERS, line_dash="dot", line_color="#E5604D")
    fig_sc.add_hline(y=MIN_ANNUAL, line_dash="dot", line_color="#E5604D")
    fig_sc.update_layout(yaxis_title="추정 연간사용량(m³, 로그)", height=585,
                         margin=dict(l=10, r=10, t=105, b=10),
                         title=dict(y=0.97, yanchor="top"),
                         legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0))
    if sc_pick.startswith("▶"):   # 재생 속도를 천천히 (프레임 1.8초, 전환 1.0초)
        try:
            for _b in fig_sc.layout.updatemenus[0].buttons:
                if _b.args[1] and _b.args[1].get("frame", {}).get("duration", 0) > 0:   # 재생 버튼
                    _b.args[1]["frame"]["duration"] = 1800
                    _b.args[1]["transition"]["duration"] = 1000
        except Exception:
            pass
    show_fig(fig_sc)
    st.caption("점선 = 포상 기준(10전, 10만 m³). 오른쪽 위 영역이 기준 충족 업체입니다.")

    st.markdown("---")
    with st.expander(f"📋 {selected_year}년 전체 업체 현황 (포상 기준 미달 포함)", expanded=False):
        all_y = agg_y.sort_values("연간사용량합계", ascending=False).reset_index()
        all_y["순위"] = np.arange(1, len(all_y) + 1)
        all_y["신규계량기 수(전)"] = all_y["신규계량기수"].astype(int)
        all_y["추정 연간사용량(m³)"] = all_y["연간사용량합계"].astype(float)
        elig_names = set(elig_y.index.tolist())

        def hl_elig(row):
            return ["background-color:#FFF4CC"] * len(row) if row["시공업체"] in elig_names else [""] * len(row)

        st.dataframe(
            center_style(all_y[["순위", "시공업체", "신규계량기 수(전)", "추정 연간사용량(m³)"]], hl_elig),
            width="stretch", hide_index=True,
            column_config={
                "순위": st.column_config.NumberColumn("순위", width="small", format="%d"),
                "신규계량기 수(전)": num_cfg("신규계량기 수(전)", "전"),
                "추정 연간사용량(m³)": num_cfg("추정 연간사용량(m³)"),
            },
        )
        st.caption("노란색 행 = 포상 기준 충족 업체")

    st.markdown("---")
    st.markdown("#### 📆 연도별 포상 기준 충족 현황 비교")
    compare_rows = []
    for y in years:
        a, e = data_by_year[y]["agg_all"], data_by_year[y]["eligible"]
        compare_rows.append({
            "연도": f"{y}년", "전체 업체 수(1종)": a.shape[0], "포상 충족 업체 수": e.shape[0],
            "충족 비율(%)": f"{e.shape[0]/a.shape[0]*100:.1f}%" if a.shape[0] > 0 else "0.0%",
            "전체 계량기 수(전)": fmt_int(a["신규계량기수"].sum()),
            "연간사용량 합계(m³)": fmt_int(a["연간사용량합계"].sum()),
        })
    compare_df = pd.DataFrame(compare_rows)

    def hl_sel_year(row):
        return ["background-color:#E3F2FD;font-weight:bold"] * len(row) if row["연도"] == f"{selected_year}년" else [""] * len(row)

    st.dataframe(center_style(compare_df, hl_sel_year), width="stretch", hide_index=True)
    st.caption("파란색 행 = 현재 선택된 연도")

# ==================================================
# 탭5: 특별포상 (산업용 · 영업용 · 업무용)
# ==================================================
with tab_special:
    st.subheader("🏅 특별포상 - 산업용 · 영업용 · 업무용 별도 실적")
    st.caption("전체 1위 포상과 별도로, 영업용 1위는 특별포상 대상입니다. 용도를 바꿔 업무용·산업용 1위도 확인할 수 있습니다. "
               "(1종 업체 / 당해연도 / 연간사용량 = 기록월 평균 × 12)")

    # 3개 용도 1~3위 요약
    cols = st.columns(3)
    for col, u in zip(cols, SPECIAL_USES):
        r_ = special_rank(df_proc, u)
        with col:
            st.markdown(f"##### {u}")
            if r_.empty:
                st.info("실적 없음")
            else:
                for _, x in r_.head(3).iterrows():
                    medal = {1: "🥇", 2: "🥈", 3: "🥉"}[int(x["순위"])]
                    st.write(f"{medal} **{x['시공업체']}** — {fmt_int(x['연간사용량'])} m³ ({int(x['전수'])}전)")

    st.markdown("---")
    use_sel = st.radio("용도 선택", SPECIAL_USES, horizontal=True, index=0)
    rk = special_rank(df_proc, use_sel)
    if rk.empty:
        st.info(f"{use_sel} 실적이 없습니다.")
    else:
        rk_disp = rk.rename(columns={"연간사용량": "추정 연간사용량(m³)", "전수": "전수(전)"}).copy()

        def hl_first(row):
            return ["background-color:#FFD700;font-weight:bold"] * len(row) if row["순위"] == 1 else [""] * len(row)

        st.markdown(f"#### 📋 {use_sel} 업체별 실적 순위")
        st.dataframe(
            center_style(rk_disp[["순위", "시공업체", "전수(전)", "추정 연간사용량(m³)", "전당 평균(m³/전)", "용도 내 점유율"]]
                         .assign(**{"용도 내 점유율": rk_disp["용도 내 점유율"].map(lambda x: f"{x*100:.1f}%")}), hl_first),
            width="stretch", hide_index=True,
            column_config={"순위": st.column_config.NumberColumn("순위", width="small", format="%d"),
                           "전수(전)": num_cfg("전수(전)", "전"),
                           "추정 연간사용량(m³)": num_cfg("추정 연간사용량(m³)"),
                           "전당 평균(m³/전)": num_cfg("전당 평균(m³/전)")},
        )
        fig_s = px.bar(rk_disp.head(15), x="시공업체", y="추정 연간사용량(m³)", text="추정 연간사용량(m³)",
                       color_discrete_sequence=["#FFB300"])
        fig_s.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig_s.update_layout(xaxis_title="시공업체", yaxis_title=f"{use_sel} 추정 연간사용량(m³)", margin=dict(l=10, r=10, t=40, b=10))
        show_fig(fig_s)

        st.markdown("---")
        st.markdown(f"#### 🔎 {use_sel} 노력 분석 (어느 부분에 노력했나)")
        comp_opts = rk["시공업체"].tolist()
        comp_sel = st.selectbox("분석 업체 (기본 = 해당 용도 1위)", comp_opts, index=0, key=f"eff_{use_sel}")
        ea = effort_analysis(df_proc, use_sel, comp_sel, global_year)
        k = ea["kpi"]
        kpi_row([
            {"label": f"{use_sel} 시공 전수", "value": f"{k['전수']:,}", "unit": "전", "tone": "primary",
             "sub": f"전당 평균 {fmt_int(k['전당평균'])} m³"},
            {"label": "추정 연간사용량", "value": fmt_int(k["사용량"]), "unit": "m³", "tone": "green"},
            {"label": "용도 내 점유율(사용량)", "value": f"{k['점유율']*100:.1f}", "unit": "%", "tone": "gold"},
            {"label": "2위 대비", "value": "-" if np.isnan(k["2위대비"]) else f"{k['2위대비']:.1f}", "unit": "배"},
            {"label": "기존주택 개발", "value": f"{k['기존주택수']:,}", "unit": "전", "sub": f"{k['기존주택비율']*100:.0f}% (참고)"},
        ])

        st.success("\n\n".join(ea["sents"]))

        e1, e2 = st.columns(2)
        with e1:
            st.markdown("##### ① 업종별 개발 현황")
            kd = ea["kind"].copy()
            fig_k = px.bar(kd, x="자체업종명", y="사용량", text="사용량")
            fig_k.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            fig_k.update_layout(xaxis_title="업종", yaxis_title="연간사용량(m³)", margin=dict(l=10, r=10, t=30, b=10))
            show_fig(fig_k)
            kd_show = pd.DataFrame({
                "업종": kd["자체업종명"], "전수(전)": kd["전수"], "연간사용량(m³)": kd["사용량"].map(lambda x: f"{x:,.0f}"),
                "사용량 비중": kd["사용량 비중"].map(lambda x: f"{x*100:.1f}%"),
                "업종 내 점유율(전수)": kd["업종 내 점유율(전수)"].map(lambda x: f"{x*100:.1f}%"),
            })
            st.dataframe(center_style(kd_show), width="stretch", hide_index=True)
        with e2:
            st.markdown("##### ② 고객 규모(계량기 등급)별")
            gd = ea["grade"].copy()
            fig_g = px.bar(gd, x="규모", y="사용량", text="사용량")
            fig_g.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            fig_g.update_layout(xaxis_title="규모", yaxis_title="연간사용량(m³)", margin=dict(l=10, r=10, t=30, b=10))
            show_fig(fig_g)
            gd_show = pd.DataFrame({"규모": gd["규모"], "전수(전)": gd["전수"],
                                    "연간사용량(m³)": gd["사용량"].map(lambda x: f"{x:,.0f}"),
                                    "사용량 비중": gd["사용량 비중"].map(lambda x: f"{x*100:.1f}%")})
            st.dataframe(center_style(gd_show), width="stretch", hide_index=True)

        st.markdown("##### ③ 월별 시공 추이 (공급승인월 기준)")
        mon = ea["month"]
        fig_m = px.bar(mon, x="월", y="시공 전수", text="시공 전수")
        fig_m.update_traces(textposition="outside")
        fig_m.update_layout(xaxis_title="월", yaxis_title="시공 전수(전)", margin=dict(l=10, r=10, t=30, b=10))
        show_fig(fig_m)

        st.markdown("##### ④ 대형 고객 Top 5")
        tp = ea["top"].copy()
        if "연간사용량_추정" in tp.columns:
            tp = tp.rename(columns={"연간사용량_추정": "연간사용량(m³)"})
        st.dataframe(center_style(tp), width="stretch", hide_index=True,
                     column_config={"연간사용량(m³)": num_cfg("연간사용량(m³)")})
        st.caption("※ 기존주택 개발 비율은 '분석시행_최초공급승인일자'가 비어 있으면 기존공급관 구간(1)으로 인정하는 규칙의 결과라, 영업용은 대부분 높게 나옵니다(참고 지표).")

        if use_sel == "영업용":
            st.markdown("##### ⑤ 프랜차이즈 브랜드별 개발 현황")
            extra = st.text_input("브랜드 추가 (형식: 브랜드명=키워드1,키워드2 / 여러 개는 ; 로 구분)", "",
                                  key=f"fr_extra_{comp_sel}", help="예) 티엠티피자=티엠티;병아리김밥=병아리김밥")
            brands = {k: list(v) for k, v in FRANCHISE_BRANDS.items()}
            for part in [p for p in extra.split(";") if "=" in p]:
                b_, k_ = part.split("=", 1)
                brands[b_.strip()] = [x.strip() for x in k_.split(",") if x.strip()]
            fr = franchise_analysis(ea["mine"], brands)
            if fr.empty:
                st.info("고객명에서 확인되는 프랜차이즈가 없습니다.")
            else:
                tot_u = ea["mine"]["연간사용량_추정"].sum()
                kpi_row([
                    {"label": "프랜차이즈 확인 전수", "value": f"{int(fr['전수'].sum()):,}", "unit": "전", "tone": "primary"},
                    {"label": "프랜차이즈 사용량", "value": fmt_int(fr["연간사용량(m³)"].sum()), "unit": "m³", "tone": "green"},
                    {"label": "영업용 사용량 대비", "value": f"{fr['연간사용량(m³)'].sum()/tot_u*100:.1f}" if tot_u else "-", "unit": "%", "tone": "gold"},
                ])
                top_n = fr.iloc[0]
                top_u = fr.sort_values("연간사용량(m³)", ascending=False).iloc[0]
                st.success(f"전수가 가장 많은 브랜드는 **{top_n['브랜드']}** ({int(top_n['전수'])}전), "
                           f"사용량이 가장 큰 브랜드는 **{top_u['브랜드']}** ({fmt_int(top_u['연간사용량(m³)'])} m³)")
                fig_f = px.bar(fr.head(15), x="브랜드", y="연간사용량(m³)", text="전수")
                fig_f.update_traces(texttemplate="%{text}전", textposition="outside")
                fig_f.update_layout(xaxis_title="브랜드", yaxis_title="연간사용량(m³)", margin=dict(l=10, r=10, t=30, b=10))
                show_fig(fig_f)
                st.dataframe(center_style(fr), width="stretch", hide_index=True,
                             column_config={"연간사용량(m³)": num_cfg("연간사용량(m³)")})
                st.caption("※ 고객명 키워드로 분류한 결과입니다(비케이알=버거킹 운영사로 합산). 위 입력칸으로 브랜드를 추가하면 바로 반영됩니다.")

# ==================================================
# 탭6: 최종분석
# ==================================================
with tab_final:
    st.subheader("※ 최종분석 - 종합점수 기반 포상 추천")
    st.markdown(f"""
- 팀별평가표 「종합」시트의 **경영일반 · 수요개발관리 · 품질관리 · 감점** 최종 점수를 연도별로 내장했습니다. (표에서 직접 수정 가능, 수정값은 연도별로 유지)
- 2-3항목(기존주택 개발수)은 `수요개발관리` 점수에 반영되어 있어 **총점 기준 순위**만 사용합니다.
- **우수업체** = 총점 1위 & {AWARD_MIN_SCORE}점 이상 / **특별포상** = 영업용 순위에서 우수업체를 제외한 최상위(포상 기준 충족 업체).
""")
    preset = EVAL_FINAL.get(global_year)
    if preset:
        base = pd.DataFrame(preset, columns=["업체", "경영일반", "수요개발관리", "품질관리", "감점"])
    else:
        base = pd.DataFrame({"업체": eligible.index.tolist(), "경영일반": 0.0, "수요개발관리": 0.0, "품질관리": 0.0, "감점": 0.0})
        st.info(f"{global_year}년 최종 점수가 내장되어 있지 않아 0으로 시작합니다. 점수를 입력하세요.")
    edited = st.data_editor(base, width="stretch", hide_index=True, num_rows="dynamic",
                            key=f"eval_{global_year}_{'x' if excl_transport else 'i'}")
    ev = edited.copy()
    for c in ["경영일반", "수요개발관리", "품질관리", "감점"]:
        ev[c] = pd.to_numeric(ev[c], errors="coerce").fillna(0)
    ev["총점"] = ev["경영일반"] + ev["수요개발관리"] + ev["품질관리"] - ev["감점"]
    ev["순위"] = ev["총점"].rank(method="min", ascending=False).astype(int)
    ev = ev.sort_values(["순위", "업체"]).reset_index(drop=True)
    ev["포상"] = np.where((ev["순위"] == 1) & (ev["총점"] >= AWARD_MIN_SCORE), "우수업체 포상", "")
    best = ev.loc[ev["포상"] != "", "업체"].tolist()

    rk_sp = special_rank(df_proc, "영업용")
    cand = rk_sp[rk_sp["시공업체"].isin(eligible.index) & ~rk_sp["시공업체"].isin(best)]
    sp_first = cand["시공업체"].iloc[0] if not cand.empty else None
    if sp_first:
        m = ev["업체"] == sp_first
        ev.loc[m, "포상"] = ev.loc[m, "포상"].map(lambda x: (x + " + " if x else "") + "영업용 특별포상")

    def hl_awards(row):
        return ["background-color:#FFF4CC"] * len(row) if row["포상"] else [""] * len(row)

    st.dataframe(center_style(ev[["순위", "업체", "경영일반", "수요개발관리", "품질관리", "감점", "총점", "포상"]], hl_awards),
                 width="stretch", hide_index=True)
    msg = []
    if best:
        msg.append(f"우수업체: **{', '.join(best)}**")
    elif not ev.empty:
        msg.append(f"총점 1위가 {AWARD_MIN_SCORE}점 미만이라 우수업체 시상 기준 미충족")
    if sp_first:
        msg.append(f"영업용 특별포상: **{sp_first}**")
    st.caption("- 노란색 행이 포상 대상. " + " / ".join(msg) +
               f" (수송용 {'제외' if excl_transport else '포함'} 기준, 영업용 순위는 탭5 기준)")
    if len(ev) and (ev["순위"] == 1).sum() > 1:
        st.warning("총점 1위가 동점입니다. 동점 처리 기준을 확인하세요.")

# ==================================================
# 탭7: 연간분석
# ==================================================
with tab_yearly:
    st.subheader("📆 연간 추이 분석")
    data_by_year_t6, years_t6 = data_by_year, years
    if not years_t6:
        st.info("연간 분석에 사용할 연도별 파일을 찾지 못했습니다.")
    else:
        st.markdown(f"- 분석 대상 연도: **{', '.join(map(str, years_t6))}년**  (모든 연도에 동일한 2026 추정 로직 적용)")
        sub1, sub2, sub3, sub4 = st.tabs(["연도별 포상대상 현황", "연도별 용도 패턴", "업체별 연간 실적 추이", "연도별 Top-N 업체"])

        with sub1:
            st.markdown("#### 🏆 연도별 포상 기준 충족 현황")
            rows = []
            for y in years_t6:
                a, e = data_by_year_t6[y]["agg_all"], data_by_year_t6[y]["eligible"]
                rows.append({"연도": y, "전체 시공업체 수(1종)": a.shape[0], "포상 기준 충족 업체 수": e.shape[0],
                             "포상 기준 충족 비율(%)": e.shape[0] / a.shape[0] * 100 if a.shape[0] > 0 else 0,
                             "전체 신규계량기 수(전)": a["신규계량기수"].sum(), "추정 연간사용량 합계(m³)": a["연간사용량합계"].sum()})
            ys = pd.DataFrame(rows)
            disp = ys.copy()
            disp["포상 기준 충족 비율(%)"] = disp["포상 기준 충족 비율(%)"].map(lambda x: f"{x:.1f}%")
            st.dataframe(center_style(disp), width="stretch", hide_index=True,
                         column_config={"연도": st.column_config.NumberColumn("연도", format="%d"),
                                        "전체 신규계량기 수(전)": num_cfg("전체 신규계량기 수(전)", "전"),
                                        "추정 연간사용량 합계(m³)": num_cfg("추정 연간사용량 합계(m³)")})
            fig_l1 = px.line(ys, x="연도", y=["전체 시공업체 수(1종)", "포상 기준 충족 업체 수"], markers=True)
            fig_l1.update_layout(yaxis_title="업체 수(개)", legend_title="구분", margin=dict(l=10, r=10, t=40, b=10))
            show_fig(fig_l1)
            fig_l2 = px.line(ys, x="연도", y="포상 기준 충족 비율(%)", markers=True)
            fig_l2.update_layout(yaxis_title="포상 기준 충족 비율(%)", margin=dict(l=10, r=10, t=40, b=10))
            show_fig(fig_l2)

        with sub2:
            st.markdown("#### 🔍 연도별 용도별 사용량 패턴 변화")
            rows_cat, rows_type = [], []
            for y in years_t6:
                df_y = data_by_year_t6[y]["df_proc"]
                dh = df_y[df_y["용도"] == "단독주택"]
                dnr = df_y[(df_y["용도"] != "단독주택") & (df_y["용도"] != "공동주택")]
                rows_cat += [{"연도": y, "대분류": "가정용(공동주택 제외)", "연간사용량(m³)": dh["연간사용량_추정"].sum()},
                             {"연도": y, "대분류": "가정용외", "연간사용량(m³)": dnr["연간사용량_추정"].sum()}]
                ut = dnr.groupby("용도")["연간사용량_추정"].sum().reset_index()
                ut["연도"] = y
                rows_type.append(ut)
            cat_df = pd.DataFrame(rows_cat)
            fig_cat = px.bar(cat_df, x="연도", y="연간사용량(m³)", color="대분류", barmode="group", text="연간사용량(m³)")
            fig_cat.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            fig_cat.update_layout(yaxis_title="연간사용량(m³)", margin=dict(l=10, r=10, t=40, b=10))
            show_fig(fig_cat)

            type_df = pd.concat(rows_type, ignore_index=True) if rows_type else None
            st.markdown("---")
            st.markdown("##### 📎 가정용외 세부 용도별 추세")
            if type_df is None or type_df.empty:
                st.info("가정용외 세부 용도 데이터가 없습니다.")
            else:
                top_types = type_df.groupby("용도")["연간사용량_추정"].sum().sort_values(ascending=False).head(10).index.tolist()
                sel_types = st.multiselect("비교할 용도 선택", top_types, default=top_types[:3])
                if sel_types:
                    fig_ty = px.line(type_df[type_df["용도"].isin(sel_types)], x="연도", y="연간사용량_추정", color="용도", markers=True)
                    fig_ty.update_layout(yaxis_title="연간사용량(m³)", margin=dict(l=10, r=10, t=40, b=10))
                    show_fig(fig_ty)

        with sub3:
            st.markdown("#### 🏗 업체별 연간 실적 추이")
            comp_set = set()
            for y in years_t6:
                comp_set.update(data_by_year_t6[y]["agg_all"].index.tolist())
            sel_comp = st.selectbox("시공업체 선택", sorted(comp_set))
            rows_comp = []
            for y in years_t6:
                a = data_by_year_t6[y]["agg_all"]
                if sel_comp in a.index:
                    r = a.loc[sel_comp]
                    rows_comp.append({"연도": y, "신규계량기 수(전)": r["신규계량기수"], "추정 연간사용량 합계(m³)": r["연간사용량합계"]})
                else:
                    rows_comp.append({"연도": y, "신규계량기 수(전)": 0, "추정 연간사용량 합계(m³)": 0})
            ct = pd.DataFrame(rows_comp)
            ca, cb = st.columns(2)
            with ca:
                fig_m2 = px.line(ct, x="연도", y="신규계량기 수(전)", markers=True)
                fig_m2.update_layout(yaxis_title="신규계량기 수(전)", margin=dict(l=10, r=10, t=40, b=10))
                show_fig(fig_m2)
            with cb:
                fig_u = px.line(ct, x="연도", y="추정 연간사용량 합계(m³)", markers=True)
                fig_u.update_layout(yaxis_title="추정 연간사용량 합계(m³)", margin=dict(l=10, r=10, t=40, b=10))
                show_fig(fig_u)
            st.dataframe(center_style(ct), width="stretch", hide_index=True,
                         column_config={"연도": st.column_config.NumberColumn("연도", format="%d"),
                                        "신규계량기 수(전)": num_cfg("신규계량기 수(전)", "전"),
                                        "추정 연간사용량 합계(m³)": num_cfg("추정 연간사용량 합계(m³)")})

        with sub4:
            st.markdown("#### 🌟 연도별 Top-N 포상 후보 비교")
            year_sel = st.selectbox("연도 선택", years_t6, index=len(years_t6) - 1)
            top_n = st.slider("Top-N 범위 선택", min_value=3, max_value=15, value=10)
            ay = data_by_year_t6[year_sel]["agg_all"].copy().sort_values("연간사용량합계", ascending=False).head(top_n).reset_index()
            ay["추정 연간사용량 합계(m³)"] = ay["연간사용량합계"].astype(float)
            ay["신규계량기 수(전)"] = ay["신규계량기수"].astype(int)
            ay["순위"] = np.arange(1, len(ay) + 1)
            st.dataframe(center_style(ay[["순위", "시공업체", "신규계량기 수(전)", "추정 연간사용량 합계(m³)"]]),
                         width="stretch", hide_index=True,
                         column_config={"순위": st.column_config.NumberColumn("순위", width="small", format="%d"),
                                        "신규계량기 수(전)": num_cfg("신규계량기 수(전)", "전"),
                                        "추정 연간사용량 합계(m³)": num_cfg("추정 연간사용량 합계(m³)")})
            fig_top = px.bar(ay, x="시공업체", y="연간사용량합계", text="추정 연간사용량 합계(m³)")
            fig_top.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            fig_top.update_layout(xaxis_title="시공업체", yaxis_title="추정 연간사용량 합계(m³)", margin=dict(l=10, r=10, t=40, b=10))
            show_fig(fig_top)
