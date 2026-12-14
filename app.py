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
    fig.update_yaxes(gridcolor="#E9EDF6", zeroline=False, hoverformat=",.0f")   # 마우스 오버 값도 정수로
    try:
        fig.update_traces(marker_cornerradius=6, selector=dict(type="bar"))
    except Exception:
        pass
    return fig


def show_fig(fig):
    st.plotly_chart(style_fig(fig), width="stretch")


BASE_DIR = Path(__file__).parent

# 연도별 전체 등록 업체 수 (가스시설공사 1종 등록업체, 등록말소 제외) - 확인되는 연도만 입력
REGISTERED_FIRMS = {2026: 247}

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
    df = df.copy()
    for _c in df.columns:                       # 소수점은 모두 반올림해서 정수로 표시
        if pd.api.types.is_float_dtype(df[_c]):
            df[_c] = df[_c].round(0).astype("Int64")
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
        신규계량기수=("계량기번호", "size"),
        연간사용량합계=("연간사용량_추정", "sum"),
        기존주택개발수=("기존주택", "sum"),
    )
    agg["계량기당_평균연간사용량"] = agg["연간사용량합계"] / agg["신규계량기수"]

    eligible = agg[(agg["신규계량기수"] >= MIN_METERS) & (agg["연간사용량합계"] >= MIN_ANNUAL)].copy()
    eligible = eligible.sort_values("연간사용량합계", ascending=False)
    eligible["순위"] = np.arange(1, len(eligible) + 1)

    usage_by_type = (
        df.groupby(["시공업체", "용도"])
        .agg(연간사용량_추정=("연간사용량_추정", "sum"), 전수=("계량기번호", "size"))
        .reset_index()
    )
    df_nonres = df[(df["용도"] != "단독주택") & (df["용도"] != "공동주택")].copy()
    usage_by_type_nonres = (
        df_nonres.groupby(["시공업체", "용도"])
        .agg(연간사용량_추정=("연간사용량_추정", "sum"), 전수=("계량기번호", "size"))
        .reset_index()
    )
    return df, agg, eligible, usage_by_type, usage_by_type_nonres, month_cols


@st.cache_data
def count_firms_with_work(df_raw: pd.DataFrame, year: int, exclude_transport: bool = True) -> int:
    """시공실적이 있는 1종 업체 수 (공동주택 포함) - 보고서의 '시공실적 有 업체'와 같은 기준"""
    return int(preprocess(df_raw, year=year, include_apt=True, exclude_transport=exclude_transport)[1].shape[0])


@st.cache_data
def count_meters_all(df_raw: pd.DataFrame, year: int) -> int:
    """공동주택 제외 신규계량기 수 (수송용 포함) - 보고서 '시공업종별 실적(제1종)' 표에서 공동주택을 뺀 값과 같은 기준"""
    return int(preprocess(df_raw, year=year, include_apt=False, exclude_transport=False)[1]["신규계량기수"].sum())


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
    r = d.groupby("시공업체").agg(전수=("계량기번호", "size"), 연간사용량=("연간사용량_추정", "sum")).reset_index()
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
            rows.append({"브랜드": brand, "전수": sub["계량기번호"].size,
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
    my_sum, my_n = mine["연간사용량_추정"].sum(), mine["계량기번호"].size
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
    by_kind = mine.groupby("자체업종명").agg(전수=("계량기번호", "size"), 사용량=("연간사용량_추정", "sum")).reset_index()
    all_kind = all_use.groupby("자체업종명").agg(전체전수=("계량기번호", "size")).reset_index()
    by_kind = by_kind.merge(all_kind, on="자체업종명", how="left")
    by_kind["사용량 비중"] = by_kind["사용량"] / my_sum if my_sum else 0
    by_kind["업종 내 점유율(전수)"] = by_kind["전수"] / by_kind["전체전수"]
    out["kind"] = by_kind.sort_values("사용량", ascending=False)
    # 등급별
    g = pd.to_numeric(mine.get("등급"), errors="coerce")
    rows = []
    for lo, hi, lab in GRADE_BINS:
        m = mine[(g >= lo) & (g <= hi)]
        rows.append({"규모": lab, "전수": m["계량기번호"].size, "사용량": m["연간사용량_추정"].sum()})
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
    sents.append(f"⑤ 월 평균 {k['전수']/12:.0f}전, 최대 월 {int(mon['시공 전수'].max())}전")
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
        "meters": count_meters_all(pinfo["raw"], prev_year),
        "usage": float(p_agg["연간사용량합계"].sum()),
        "top": p_el.index[0] if not p_el.empty else "-",
        "top_usage": float(p_el["연간사용량합계"].iloc[0]) if not p_el.empty else 0.0,
    }
meters_now = count_meters_all(raw_df_year, global_year)            # 수송용 포함 (보고서 기준)
n_transport = meters_now - int(agg_all["신규계량기수"].sum())      # 평가에서 제외한 수송용 전수
top_now = eligible.index[0] if not eligible.empty else "-"
top_usage_now = float(eligible["연간사용량합계"].iloc[0]) if not eligible.empty else 0.0


def cmp_kw(key, cur, unit="", fmt=lambda x: f"{x:,.0f}"):
    if pv is None:
        return {}
    return {"prev_label": f"{prev_year}년", "prev_value": fmt(pv[key]) + (f" {unit}" if unit else ""),
            "delta": delta_html(cur, pv[key], unit)}


kpi_row([
    {"label": "시공실적 有 업체 (1종)", "value": f"{n_work:,}", "unit": "개", "tone": "primary",
     "sub": (f"전체 등록 업체 {REGISTERED_FIRMS[global_year]:,}개" if global_year in REGISTERED_FIRMS else f"시공실적 {n_work:,}개 업체"),
     **cmp_kw("work", n_work, "개")},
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

st.caption(f"※ 신규계량기 {meters_now:,}전 = 제1종 시공실적 − 공동주택(아파트). 수송용 {n_transport:,}전이 포함된 값이며, "
           f"추정 연간사용량·순위에서는 수송용을 제외합니다.")

tab_year_select, tab_special = st.tabs(
    ["📅 연도별 포상 현황", "🏅 특별포상(산업·영업·업무)"]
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
    sc_opts = [f"{y}년" for y in years] + (["▶ 연도별 변화", "🧭 충족 업체 이동 경로"] if len(years) > 1 else [])
    sc_pick = st.radio("연도", sc_opts, index=years.index(selected_year), horizontal=True,
                       key="sc_year_pick", label_visibility="collapsed")
    frames = []
    for y in years:
        t = data_by_year[y]["agg_all"].reset_index()[["시공업체", "신규계량기수", "연간사용량합계"]].copy()
        t["연도"] = f"{y}년"
        frames.append(t)
    sc_all = pd.concat(frames, ignore_index=True)
    sc_all = sc_all[(sc_all["신규계량기수"] > 0) & (sc_all["연간사용량합계"] > 0)].copy()
    # 색상: 최신 연도(기준 연도) 대상 업체 = 노란색 / 23~26년 중 한 번이라도 기준을 충족한 그 외 업체 = 보라색 / 나머지 = 회색
    #       (같은 업체는 모든 연도에서 같은 색 → 연도별 이동을 따라가며 볼 수 있음. 해당 연도의 충족 여부는 배경색 구역으로 확인)
    ref_year = years[-1]
    _met_any = sc_all[(sc_all["신규계량기수"] >= MIN_METERS) & (sc_all["연간사용량합계"] >= MIN_ANNUAL)]["시공업체"].unique()
    _targets = set(data_by_year[ref_year]["eligible"].index)
    LBL_T, LBL_P, LBL_G = f"{ref_year}년 대상 업체", f"기준 충족 이력 업체 ({ref_year}년 제외)", "그 외 업체"
    sc_all["구분"] = np.where(sc_all["시공업체"].isin(_targets), LBL_T,
                            np.where(sc_all["시공업체"].isin(_met_any), LBL_P, LBL_G))
    sc_all["연간사용량(m³)"] = sc_all["연간사용량합계"].astype(float)
    cmap = {LBL_T: "#FFB300", LBL_P: "#8E44AD", LBL_G: "#9AA7C2"}
    cat_ord = {"구분": [LBL_G, LBL_P, LBL_T]}          # 그리는 순서: 회색 → 보라 → 노랑(맨 위)
    sc_all["충족"] = (sc_all["신규계량기수"] >= MIN_METERS) & (sc_all["연간사용량합계"] >= MIN_ANNUAL)
    n_grp = sc_all[sc_all["충족"]].groupby(["연도", "구분"]).size().unstack(fill_value=0)      # 해당 연도에 실제 기준 충족한 업체 구성
    n_tgt_present = sc_all[sc_all["구분"] == LBL_T].groupby("연도").size().to_dict()          # 해당 연도에 실적이 있는 최신연도 대상 업체 수
    rng_x = [0.7, float(sc_all["신규계량기수"].max()) * 1.5]            # px 로그축 range는 실제 값 단위
    rng_y = [float(sc_all["연간사용량(m³)"].min()) * 0.6, float(sc_all["연간사용량(m³)"].max()) * 1.6]
    path_mode = sc_pick.startswith("🧭")
    if path_mode:
        targets = data_by_year[ref_year]["eligible"].index.tolist()
        pdf = sc_all[sc_all["시공업체"].isin(targets)].sort_values(["시공업체", "연도"]).copy()
        pdf["연도표시"] = pdf["연도"].str.replace("년", "")
        order = [t for t in targets if t in set(pdf["시공업체"])]
        # 이동이 잘 보이도록 축을 대상 업체 범위로 확대
        rng_x = [min(float(pdf["신규계량기수"].min()), MIN_METERS) * 0.6, float(pdf["신규계량기수"].max()) * 1.6]
        rng_y = [min(float(pdf["연간사용량(m³)"].min()), MIN_ANNUAL) * 0.6, float(pdf["연간사용량(m³)"].max()) * 1.8]
        fig_sc = px.line(pdf, x="신규계량기수", y="연간사용량(m³)", color="시공업체", markers=True, text="연도표시",
                         hover_name="시공업체", log_x=True, log_y=True, range_x=rng_x, range_y=rng_y,
                         labels={"신규계량기수": "신규계량기 수(전, 로그)"}, category_orders={"시공업체": order},
                         title=f"{ref_year}년 기준 충족 {len(order)}개 업체의 연도별 이동")
        fig_sc.update_traces(textposition="top center", textfont=dict(size=11), marker=dict(size=9),
                             line=dict(width=2))
        import math as _m
        for tr in fig_sc.data:                       # 업체별 이동 방향 화살표 (로그축 → log10 좌표)
            xs, ys = list(tr.x), list(tr.y)
            for a_ in range(1, len(xs)):
                fig_sc.add_annotation(x=_m.log10(xs[a_]), y=_m.log10(ys[a_]), ax=_m.log10(xs[a_ - 1]), ay=_m.log10(ys[a_ - 1]),
                                      xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3,
                                      arrowsize=1.2, arrowwidth=2, arrowcolor=tr.line.color, standoff=6, text="")
    elif sc_pick.startswith("▶"):
        sc_anim = sc_all.sort_values("연도").copy()
        # 첫 해에 없는 구분(예: 충족 후 미달)도 처음부터 트레이스가 만들어지도록 빈 점을 넣고,
        # 연도마다 트레이스 순서가 어긋나 점이 사라지는 문제를 막기 위해 프레임을 아래에서 다시 맞춘다.
        _dummy = pd.DataFrame([{"시공업체": f"_dummy_{c}", "신규계량기수": np.nan, "연간사용량(m³)": np.nan,
                                "연도": f"{years[0]}년", "구분": c} for c in cat_ord["구분"]])
        sc_anim = pd.concat([sc_anim, _dummy], ignore_index=True)
        fig_sc = px.scatter(sc_anim, x="신규계량기수", y="연간사용량(m³)", color="구분", hover_name="시공업체",
                            animation_frame="연도", animation_group="시공업체", color_discrete_map=cmap,
                            log_x=True, log_y=True, labels={"신규계량기수": "신규계량기 수(전, 로그)"},
                            range_x=rng_x, range_y=rng_y, category_orders=cat_ord)
        import plotly.graph_objects as _go
        _names = [t.name for t in fig_sc.data]
        for _f in fig_sc.frames:
            _m = {t.name: t for t in _f.data}
            _f.data = [_m[n] if n in _m else _go.Scatter(x=[], y=[], name=n, mode="markers", showlegend=False) for n in _names]
    else:
        yr = sc_pick
        fig_sc = px.scatter(sc_all[sc_all["연도"] == yr], x="신규계량기수", y="연간사용량(m³)", color="구분",
                            hover_name="시공업체", color_discrete_map=cmap, log_x=True, log_y=True,
                            labels={"신규계량기수": "신규계량기 수(전, 로그)"}, range_x=rng_x, range_y=rng_y,
                            title=f"{yr} 포상 기준 위치", category_orders=cat_ord)
    if not path_mode:
        fig_sc.update_traces(marker=dict(size=11, line=dict(width=1, color="white")))
    n_ok = {f"{y}년": int(data_by_year[y]["eligible"].shape[0]) for y in years}

    def _ok_note(label):
        _p = int(n_grp.loc[label, LBL_P]) if label in n_grp.index and LBL_P in n_grp.columns else 0
        _t = int(n_grp.loc[label, LBL_T]) if label in n_grp.index and LBL_T in n_grp.columns else 0
        _g = int(n_grp.loc[label, LBL_G]) if label in n_grp.index and LBL_G in n_grp.columns else 0
        _abs = len(_targets) - int(n_tgt_present.get(label, 0))
        _txt = (f"<b>기준 충족 {n_ok[label]}개 업체</b>"
                f"<br><span style='font-size:13px;color:#B26B00'>{ref_year}년 대상 {_t}개</span>"
                f"<span style='font-size:13px;color:#8E44AD'> + 그 외 {_p + _g}개</span>")
        if _abs > 0:
            _txt += f"<br><span style='font-size:12px;color:#6B7280'>({ref_year}년 대상 {_abs}개는 이 해 실적 없음)</span>"
        return dict(xref="paper", yref="paper", x=0.985, y=1.0, xanchor="right", yanchor="bottom", showarrow=False,
                    text=_txt, font=dict(size=20, color="#B26B00"),
                    bgcolor="rgba(255,179,0,0.14)", bordercolor="#FFB300", borderwidth=1, borderpad=8)

    if path_mode:
        pass
    elif sc_pick.startswith("▶"):
        fig_sc.update_layout(annotations=[_ok_note(f"{years[0]}년")])
        for _f in fig_sc.frames:
            _f.layout = dict(annotations=[_ok_note(_f.name)])
    else:
        fig_sc.update_layout(annotations=[_ok_note(sc_pick)])
    fig_sc.add_shape(type="rect", xref="x", yref="y", x0=MIN_METERS, x1=rng_x[1], y0=MIN_ANNUAL, y1=rng_y[1],
                     fillcolor="rgba(255,179,0,0.13)", line=dict(width=0), layer="below")   # 기준 충족 구역 배경
    fig_sc.add_vline(x=MIN_METERS, line_dash="dot", line_color="#E5604D")
    fig_sc.add_hline(y=MIN_ANNUAL, line_dash="dot", line_color="#E5604D")
    fig_sc.update_layout(yaxis_title="추정 연간사용량(m³, 로그)", height=730,
                         margin=dict(l=10, r=10, t=105, b=10),
                         title=dict(y=0.97, yanchor="top"),
                         legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, traceorder="reversed"))
    if sc_pick.startswith("▶"):   # 재생 속도를 천천히 (프레임 1.8초, 전환 1.0초)
        try:
            for _b in fig_sc.layout.updatemenus[0].buttons:
                if _b.args[1] and _b.args[1].get("frame", {}).get("duration", 0) > 0:   # 재생 버튼
                    _b.args[1]["frame"]["duration"] = 1800
                    _b.args[1]["transition"]["duration"] = 1000
        except Exception:
            pass
    show_fig(fig_sc)
    st.caption("점선 = 포상 기준(10전, 10만 m³). 연한 노란색 배경(오른쪽 위) = 해당 연도 기준 충족 구역. 노란 점 = 최신 연도 대상 업체, 보라 점 = 23~26년 중 기준을 충족한 적 있는 그 외 업체(같은 업체는 모든 연도에서 같은 색), 회색 = 그 외 업체입니다."
               + (" 🧭 선·화살표는 해당 업체의 연도별 이동 방향(숫자 = 연도)입니다." if path_mode else ""))

    # ── 그래프에 표시된 '기준 충족 업체' 리스트 (그래프 바로 아래) ──
    _list_label = f"{ref_year}년" if (path_mode or sc_pick.startswith("▶")) else sc_pick
    _ok = sc_all[(sc_all["연도"] == _list_label) & sc_all["충족"]].sort_values("연간사용량합계", ascending=False).copy()
    st.markdown(f"##### 📋 {_list_label} 기준 충족 업체 리스트 ({len(_ok)}개)")
    if len(_ok):
        _ok_tbl = pd.DataFrame({
            "순위": range(1, len(_ok) + 1),
            "시공업체": _ok["시공업체"].values,
            "구분": _ok["구분"].values,
            "신규계량기 수(전)": _ok["신규계량기수"].astype(int).values,
            "추정 연간사용량(m³)": _ok["연간사용량합계"].round(0).astype("int64").values,
        })
        def _hl_tgt(row):
            return (["background-color:#FFF6CC"] * len(row)) if row["구분"] == LBL_T else [""] * len(row)
        st.dataframe(center_style(_ok_tbl, _hl_tgt), width="stretch", hide_index=True)
        st.caption(f"노란 배경 = {ref_year}년 대상 업체 / 그 외 = 해당 연도에 기준을 충족한 다른 업체 (사용량 많은 순). "
                   "연도별 변화·이동 경로 선택 시에는 최신 연도 기준으로 표시됩니다.")
    else:
        st.info("해당 연도에 기준을 충족한 업체가 없습니다.")

    st.markdown("---")
    st.markdown("#### 🔍 연도별 용도별 사용량 패턴 변화")
    st.caption("버튼을 눌러 비교할 용도를 켜고 끌 수 있습니다. 막대 위 숫자 = 추정 연간사용량(m³) / 괄호 = 전수. (공동주택·수송용 제외, 기타 = 열병합용 등)")
    cat_rows = []
    for y in years:
        df_y = data_by_year[y]["df_proc"]
        dh = df_y[df_y["용도"] == "단독주택"]
        dnr = df_y[(df_y["용도"] != "단독주택") & (df_y["용도"] != "공동주택")]
        vals = {"가정용(공동주택 제외)": (dh["연간사용량_추정"].sum(), len(dh)),
                "가정용외 합계": (dnr["연간사용량_추정"].sum(), len(dnr))}
        for u in ["산업용", "업무용", "영업용"]:
            _d = dnr[dnr["용도"] == u]
            vals[u] = (_d["연간사용량_추정"].sum(), len(_d))
        _d = dnr[~dnr["용도"].isin(["산업용", "업무용", "영업용"])]
        vals["기타"] = (_d["연간사용량_추정"].sum(), len(_d))
        for k_, (v_, n_) in vals.items():
            cat_rows.append({"연도": f"{y}년", "구분": k_, "연간사용량(m³)": float(v_), "전수": int(n_),
                             "라벨": f"{v_:,.0f}<br>({n_:,}전)"})
    cat_df = pd.DataFrame(cat_rows)
    cat_order = ["가정용(공동주택 제외)", "가정용외 합계", "산업용", "업무용", "영업용", "기타"]
    cat_color = {"가정용(공동주택 제외)": "#0066CC", "가정용외 합계": "#86C8FF", "산업용": "#E5604D",
                 "업무용": "#2BA675", "영업용": "#FFB300", "기타": "#8A94A8"}
    pick_cat = st.pills("비교할 용도", cat_order, selection_mode="multi",
                        default=["가정용(공동주택 제외)", "가정용외 합계"], key="cat_pills")
    if not pick_cat:
        st.info("비교할 용도 버튼을 하나 이상 눌러주세요.")
    else:
        cdf = cat_df[cat_df["구분"].isin(pick_cat)]
        fig_cat = px.bar(cdf, x="연도", y="연간사용량(m³)", color="구분", barmode="group", text="라벨",
                         hover_data={"전수": True, "라벨": False},
                         category_orders={"구분": [c for c in cat_order if c in pick_cat]}, color_discrete_map=cat_color)
        fig_cat.update_traces(textposition="outside")
        fig_cat.update_layout(yaxis_title="연간사용량(m³)", legend_title="", margin=dict(l=10, r=10, t=60, b=10),
                              height=480)
        show_fig(fig_cat)

    # ---- 위 그래프에서 선택한 용도별 리스트 (용도마다: 연도별 전체량 + 업체 리스트) ----
    st.markdown("##### 📋 선택한 용도별 고객 리스트 (사용량 많은 순)")
    _non_home = ["산업용", "업무용", "영업용", "기타"]
    _sel_use = [c for c in (pick_cat or []) if c in _non_home]
    _sections = [(u_, [u_]) for u_ in _sel_use]
    if pick_cat and "가정용외 합계" in pick_cat and not _sel_use:
        _sections = [("가정용외 합계", list(_non_home))]          # 가정용외 합계만 선택 → 전체 한 묶음
    if not _sections:
        st.info("위 버튼에서 산업용 · 업무용 · 영업용 · 기타 중 하나 이상을 눌러주세요. (가정용외 합계만 눌러도 전체 순위가 나옵니다)")
    else:
        _yr = st.radio("고객 리스트 기준 연도", years, index=len(years) - 1, horizontal=True,
                       format_func=lambda x: f"{x}년", key="use_rank_year")

        def _nonhome(y):
            d_ = data_by_year[y]["df_proc"]
            d_ = d_[(d_["용도"] != "단독주택") & (d_["용도"] != "공동주택")].copy()
            d_["구분"] = np.where(d_["용도"].isin(["산업용", "업무용", "영업용"]), d_["용도"], "기타")
            _mc = get_month_cols(d_)
            d_["기록사용량"] = d_[_mc].apply(pd.to_numeric, errors="coerce").sum(axis=1) if _mc else 0.0   # 기록된 월 실제 사용량 합계
            return d_

        _nh = {y: _nonhome(y) for y in years}

        def _hl_top(row):
            return ["background-color:#FFD700;font-weight:bold"] * len(row) if row["순위"] == 1 else [""] * len(row)

        def _section(title, uses):
            st.markdown(f"**{title}**")
            # 연도별 전체량
            _yy = []
            for y in years:
                _d = _nh[y][_nh[y]["구분"].isin(uses)]
                _yy.append({"연도": f"{y}년", "예상 연간사용량(m³)": float(_d["연간사용량_추정"].sum()),
                            "기록 사용량(m³)": float(_d["기록사용량"].sum()), "전수(전)": int(len(_d)),
                            "업체 수": int(_d["시공업체"].nunique())})
            _ydf = pd.DataFrame(_yy)
            st.dataframe(center_style(_ydf, lambda r: ["background-color:#E3F2FD;font-weight:bold"] * len(r)
                                      if r["연도"] == f"{_yr}년" else [""] * len(r)),
                         width="stretch", hide_index=True,
                         column_config={"예상 연간사용량(m³)": num_cfg("예상 연간사용량(m³)"), "기록 사용량(m³)": num_cfg("기록 사용량(m³)"),
                                        "전수(전)": num_cfg("전수(전)", "전")})
            # 선택 연도 업체 리스트
            _d = _nh[_yr][_nh[_yr]["구분"].isin(uses)]
            if _d.empty:
                st.info(f"{_yr}년에는 {title} 실적이 없습니다.")
                return
            _d = _d.copy()
            _d["고객명"] = _d["고객명"].astype(str)
            _d["업종"] = _d["자체업종명"].astype(str) if "자체업종명" in _d.columns else ""
            _rk = (_d.groupby(["고객명", "시공업체"], as_index=False)
                     .agg(업종=("업종", "first"), 전수=("계량기번호", "size"), 사용량=("연간사용량_추정", "sum"),
                          기록=("기록사용량", "sum")))
            _rk = _rk.sort_values("사용량", ascending=False).reset_index(drop=True)
            _rk["순위"] = np.arange(1, len(_rk) + 1)
            _rk["비중"] = (_rk["사용량"] / _rk["사용량"].sum() * 100).map(lambda x: f"{x:.1f}%")
            _rk = _rk.rename(columns={"전수": "전수(전)", "사용량": "예상 연간사용량(m³)", "기록": "기록 사용량(m³)"})
            st.caption(f"{_yr}년 {title} 고객 리스트 · 고객 {len(_rk)}곳 ({int(_rk['전수(전)'].sum()):,}전)")
            st.dataframe(center_style(_rk[["순위", "고객명", "시공업체", "업종", "전수(전)", "예상 연간사용량(m³)", "기록 사용량(m³)", "비중"]], _hl_top),
                         width="stretch", hide_index=True, height=min(36 * (len(_rk) + 1) + 3, 460),
                         column_config={"순위": st.column_config.NumberColumn("순위", width="small", format="%d"),
                                        "전수(전)": num_cfg("전수(전)", "전"),
                                        "예상 연간사용량(m³)": num_cfg("예상 연간사용량(m³)"),
                                        "기록 사용량(m³)": num_cfg("기록 사용량(m³)")})
            st.caption("예상 연간사용량 = 기록된 월 평균 × 12 / 기록 사용량 = 실제 기록된 월(공급 후 ~ 2026.11) 사용량 합계")

        if len(_sections) == 2:
            for _col, (t_, u_) in zip(st.columns(2), _sections):
                with _col:
                    _section(t_, u_)
        else:
            for t_, u_ in _sections:
                _section(t_, u_)
                if len(_sections) > 1:
                    st.markdown("---")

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
