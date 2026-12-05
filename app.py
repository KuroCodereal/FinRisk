"""
BƯỚC 3 - Dashboard xếp hạng rủi ro tài chính (Streamlit).

    streamlit run app.py        (chạy sau du_lieu.py và mo_hinh.py)

Chỉ đọc kết quả trong thư mục outputs/, không huấn luyện lại mô hình.
"""
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit import config as st_config

# Luôn dùng giao diện nền trắng, sidebar xanh than (kể cả khi máy đang để dark mode), không cần file config.toml
THEME = {"theme.base": "light", "theme.primaryColor": "#1565a8", "theme.backgroundColor": "#ffffff",
         "theme.secondaryBackgroundColor": "#f5f7fa", "theme.textColor": "#0f172a"}
if st_config.get_option("theme.base") != "light":
    for key, value in THEME.items():
        st_config.set_option(key, value)
    st.rerun()

OUT = "outputs"
GREEN, RED, LIGHT, PALE = "#1565a8", "#d9737a", "#9db8d8", "#c9d8ea"
ALL = "Tất cả"

st.set_page_config(page_title="Dashboard cảnh báo sớm rủi ro tài chính", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@600;700&display=swap');
.stApp{background:#ffffff;color:#0f172a;font-family:Inter,system-ui,sans-serif}
.stApp p,.stApp label,.stApp input,.stApp span:not([data-testid="stIconMaterial"]),.stApp div{font-family:Inter,system-ui,sans-serif}
[data-baseweb="input"]:focus-within,[data-baseweb="select"]>div:focus-within{border-color:#1565a8!important}
.block-container{padding-top:1.6rem;max-width:1500px}
h1{color:#1565a8!important;font:600 32px Inter,sans-serif!important;margin:0!important}
h3{color:#1565a8!important;font:500 18px Inter,sans-serif!important;margin:0 0 6px!important;padding:0!important}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#05080d 0%,#05080d 100%)}
[data-testid="stSidebar"] *{color:#fff!important}
.lg{font:700 28px Inter,sans-serif;text-align:center;margin:8px 0 36px}
.nv{font-size:13px;letter-spacing:.35em;text-align:center;opacity:.85;margin-bottom:10px}
.nav a{display:block;text-decoration:none;padding:13px 22px;border-radius:10px;font-weight:500;opacity:.92}
.nav a:hover{background:rgba(255,255,255,.10);opacity:1}
[data-testid="stSidebar"]{border-right:1px solid #111827}
.sbf{font-size:13px;opacity:.9;line-height:1.6;margin-top:40px}
[class*="st-key-card"]{background:#ffffff;border:1px solid #e5e7eb;border-radius:20px;padding:16px 18px 8px;box-shadow:0 6px 20px -14px rgba(15,23,42,.25)}
.kp{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:14px;margin:4px 0 14px}
@media(max-width:1100px){.kp{grid-template-columns:repeat(auto-fit,minmax(190px,1fr))}}
button[data-variant="segmented_control"]{border-color:#e5e7eb!important;background:#e6eef8!important;color:#0f172a!important}
button[data-variant="segmented_control"][aria-checked="true"]{background:#1565a8!important;color:#fff!important;border-color:#1565a8!important}
.stButton button,.stDownloadButton button{background:#e6eef8!important;border:0!important;color:#0f172a!important}
[data-baseweb="select"]>div,.stTextInput input{background:#ffffff!important;border-color:#e5e7eb!important}
.kc{border:1px solid #d5e1f0;border-radius:20px;padding:16px 18px;background:linear-gradient(135deg,#ffffff,#f3f8fd)}
.kl{letter-spacing:.18em;font-size:12.5px;font-weight:500;text-transform:uppercase}
.kv{font:700 30px/1.2 'JetBrains Mono',monospace;margin:4px 0 10px}
.kr{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:13px}
.pill{border:1px solid #1565a8;border-radius:8px;padding:0 8px;font-size:12px}
.dl{margin-left:auto;border-radius:8px;padding:2px 10px;font-weight:600;color:#fff}
.dl.g{background:#2e7d4f}.dl.b{background:#a8434c}.dl.n{background:#8a97a8}
.ct{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}
.bd{background:#e6eef8;border-radius:12px;padding:5px 12px;font-weight:600;white-space:nowrap;font-size:14px}
.bd small{font-weight:500;letter-spacing:.12em;color:#6b7a90;margin-left:6px;font-size:10.5px}
.br{display:flex;align-items:center;gap:10px;margin:13px 0}
.bn{width:52px;text-align:right;font-size:13px;color:#6b7a90;font-weight:600}
.bt{flex:1;position:relative;height:30px;background:#e6eef8;border-radius:4px}
.bt i{position:absolute;inset:0 auto 0 0;background:#1565a8;border-radius:4px}
.bt b{position:absolute;right:8px;top:5px;color:#0f172a;font-size:13px}
.bt b.w{color:#fff}
[data-baseweb="tab-highlight"]{background:#1565a8!important}
button[role="tab"][aria-selected="true"] p{color:#1565a8!important;font-weight:600}
.nt{font-size:12.5px;color:#6b7a90;margin:4px 0 10px}
</style>""", unsafe_allow_html=True)


# ------------------------------- DỮ LIỆU ------------------------------------
@st.cache_data
def load():
    r = lambda f: pd.read_csv(f"{OUT}/{f}", encoding="utf-8-sig")
    meta = json.load(open(f"{OUT}/meta.json", encoding="utf-8"))
    return dict(panel=r("panel_cum.csv"), scores=r("diem_rui_ro.csv"), cmp=r("so_sanh_mo_hinh.csv"),
                coef=r("he_so_logistic.csv"), imp=r("do_quan_trong.csv"), sens=r("do_nhay_nhan.csv"),
                ksel=r("kmeans_chon_k.csv"), prof=r("dac_diem_cum.csv"), clean=r("bao_cao_lam_sach.csv"),
                surv=r("kiem_tra_song_sot.csv"), meta=meta)


try:
    D = load()
except FileNotFoundError:
    st.error("Chưa có kết quả. Chạy lần lượt:  `python du_lieu.py`  rồi  `python mo_hinh.py`, sau đó mở lại trang.")
    st.stop()

M = D["meta"]
_FIN = ["Ngân hàng", "Dịch vụ tài chính", "Bảo hiểm"]   # không hiển thị trên web
for _k in ("panel", "scores"):
    D[_k] = D[_k][~D[_k].icb2.isin(_FIN)]
D["clean"] = D["clean"][~D["clean"].iloc[:, 0].astype(str).str.contains("ngân hàng|tài chính|bảo hiểm", case=False)]
NAMES = {int(k): v for k, v in M["cluster_names"].items()}
HI = int(M["high_risk_cluster"])
P = D["panel"].assign(cum=lambda d: d.Cluster.map(NAMES))
S = D["scores"].assign(cum=lambda d: d.Cluster.map(NAMES))
YEARS = sorted(P.year.unique())
LAST = YEARS[-1]
_others = iter(["#1565a8", "#1b8a9a", "#2a8a5e", "#d9822b", "#7b4fa0", "#9db8d8"])
COLOR = {k: (RED if k == HI else next(_others)) for k in NAMES}   # cụm rủi ro cao luôn màu đỏ


def pc(v, d=1):
    return "—" if v is None or pd.isna(v) else f"{v * 100:.{d}f}".replace(".", ",") + "%"


def num(v, d=2):
    return "—" if v is None or pd.isna(v) else f"{v:,.{d}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def delta(a, b, inverse=False, pp=False):
    """(chuỗi, lớp màu): g = tốt, b = xấu, n = không so được."""
    if a is None or b is None or pd.isna(a) or pd.isna(b) or (not pp and b == 0):
        return "—", "n"
    d = a - b
    txt = ("▲ " if d >= 0 else "▼ ") + (f"{abs(d) * 100:.1f} pp" if pp else f"{abs(d / b) * 100:.1f}%")
    return txt.replace(".", ","), ("g" if (d <= 0 if inverse else d >= 0) else "b")


def style(fig, h=300, legend=True):
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=legend,
                      font=dict(family="Inter, system-ui, sans-serif", color="#0f172a", size=13),
                      legend=dict(orientation="h", y=-0.12, yanchor="top", x=0.5, xanchor="center", title=None),
                      hoverlabel=dict(font_family="Inter, system-ui, sans-serif"))
    fig.update_xaxes(showgrid=False, linecolor="#e5e7eb", automargin=True)
    fig.update_yaxes(gridcolor="#e5e7eb", zeroline=False, automargin=True, ticklabelstandoff=6)
    return fig


def chart(fig, h=300, legend=True):
    st.plotly_chart(style(fig, h, legend), width="stretch", theme=None, config={"displayModeBar": False})


def title(text, badge=None):
    b = f'<span class="bd">{badge[0]}<small>SO NĂM TRƯỚC</small></span>' if badge else ""
    st.markdown(f'<div class="ct"><h3>{text}</h3>{b}</div>', unsafe_allow_html=True)


def anchor(name):
    st.markdown(f'<div id="{name}" style="position:relative;top:-70px"></div>', unsafe_allow_html=True)


# ------------------------------- SIDEBAR ------------------------------------
src = "Excel + vnfinancialdata" if M.get("library_years") and len(M["library_years"]) < len(M["years"]) else \
      ("vnfinancialdata (BCTC hợp nhất)" if M.get("library_years") else "File Excel")
with st.sidebar:
    st.markdown(f"""<div class="lg">FinRisk</div><div class="nv">ĐIỀU HƯỚNG</div>
<div class="nav"><a href="#tong-quan" target="_self">Tổng quan</a><a href="#phan-cum" target="_self">Phân cụm</a>
<a href="#canh-bao" target="_self">Cảnh báo sớm</a><a href="#mo-hinh" target="_self">Hiệu năng mô hình</a></div>
<div class="sbf">Nguồn: {src}<br>Mẫu: {M["sample"]}, {YEARS[0]}–{LAST}<br>Mô hình chính: {M["main_model"]}<br>
Nhãn rủi ro: ≥ {M["risk_min_flags"]}/3 dấu hiệu năm sau<br>Điểm dự báo cho năm {M["score_year"]}</div>""",
                unsafe_allow_html=True)

# ------------------------------- BỘ LỌC -------------------------------------
st.session_state.setdefault("year", LAST)


def clear():
    st.session_state.update(year=LAST, ind=ALL, ex=ALL, cl=ALL, q="")


anchor("tong-quan")
h1, h2 = st.columns([3, 2], vertical_alignment="center")
h1.markdown("<h1>Tổng quan rủi ro tài chính</h1>", unsafe_allow_html=True)
Y = h2.segmented_control("Năm", YEARS, key="year", label_visibility="collapsed") or LAST

with st.container(key="card_filter"):
    f = st.columns([1.4, 1, 1.4, 1.4, 0.7], vertical_alignment="bottom")
    ind = f[0].selectbox("Ngành", [ALL] + sorted(P.icb2.dropna().unique()), key="ind")
    ex = f[1].selectbox("Sàn", [ALL] + sorted(P.exchange.dropna().unique()), key="ex")
    cl = f[2].selectbox("Cụm", [ALL] + [f"{k} · {n}" for k, n in NAMES.items()], key="cl")
    q = f[3].text_input("Mã / công ty", key="q", placeholder="Tìm…").strip().lower()
    f[4].button("Xóa bộ lọc", on_click=clear, width="stretch")


def flt(d):
    m = pd.Series(True, index=d.index)
    if ind != ALL:
        m &= d.icb2 == ind
    if ex != ALL:
        m &= d.exchange == ex
    if cl != ALL:
        m &= d.Cluster == int(cl.split(" · ")[0])
    if q:
        m &= (d.ticker.str.lower() + " " + d.company.astype(str).str.lower()).str.contains(q, regex=False)
    return d[m]


A, SC = flt(P), flt(S)
cur, prev = A[A.year == Y], A[A.year == Y - 1]


def stat(a):
    l = a[a.Risk.notna()]
    return dict(n=len(a), roa=a.ROA.median(), dr=a.DR.median(), cr=a.CR.median(),
                rk=l.Risk.mean() if len(l) else np.nan)


s, p = stat(cur), stat(prev)


def card(label, val, pval, d):
    return (f'<div class="kc"><div class="kl">{label}</div><div class="kv">{val}</div><div class="kr">'
            f'<span class="pill">Năm trước</span><span>{pval}</span><span class="dl {d[1]}">{d[0]}</span></div></div>')


st.markdown('<div class="kp">' + "".join([
    card("Doanh nghiệp", num(s["n"], 0), num(p["n"], 0) if len(prev) else "—", delta(s["n"], p["n"] if len(prev) else None)),
    card("ROA trung vị", pc(s["roa"]), pc(p["roa"]), delta(s["roa"], p["roa"], pp=True)),
    card("Nợ / Tổng tài sản", pc(s["dr"]), pc(p["dr"]), delta(s["dr"], p["dr"], inverse=True, pp=True)),
    card("Thanh toán hiện hành", num(s["cr"]), num(p["cr"]), delta(s["cr"], p["cr"])),
    card("Rủi ro năm sau", pc(s["rk"]), pc(p["rk"]), delta(s["rk"], p["rk"], inverse=True, pp=True)),
]) + "</div>", unsafe_allow_html=True)

# ------------------------------- HÀNG 1 -------------------------------------
c1, c2 = st.columns([1.35, 1])
with c1, st.container(key="card_trend"):
    title("ROA, nợ và số doanh nghiệp theo năm", delta(s["roa"], p["roa"], pp=True))
    g = A.groupby("year").agg(n=("ticker", "size"), roa=("ROA", "median"), dr=("DR", "median")).reindex(YEARS)
    fig = go.Figure()
    fig.add_bar(x=g.index, y=g.n, name="Số doanh nghiệp", marker_color=LIGHT, marker_cornerradius=10,
                hovertemplate="%{y} doanh nghiệp<extra></extra>")
    fig.add_scatter(x=g.index, y=g.roa * 100, name="ROA trung vị", yaxis="y2", mode="lines+markers",
                    line=dict(color=GREEN, width=3, shape="spline"), hovertemplate="ROA %{y:.1f}%<extra></extra>")
    fig.add_scatter(x=g.index, y=g.dr * 100, name="Nợ/TTS trung vị", yaxis="y2", mode="lines+markers",
                    line=dict(color=RED, width=2, dash="dash", shape="spline"), hovertemplate="Nợ/TTS %{y:.1f}%<extra></extra>")
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", ticksuffix="%", showgrid=False),
                      xaxis=dict(tickmode="array", tickvals=YEARS), bargap=0.45, hovermode="x unified")
    chart(fig, 320)

with c2, st.container(key="card_ind"):
    title(f"Doanh nghiệp và cụm rủi ro cao theo ngành ({Y})")
    mode = st.segmented_control("Kiểu", ["Chồng", "Cạnh nhau"], default="Chồng", key="stack",
                                label_visibility="collapsed")
    g = cur.groupby("icb2").agg(n=("ticker", "size"), hi=("Cluster", lambda c: (c == HI).sum()))
    g = g.sort_values("n").tail(12)
    fig = go.Figure()
    if mode == "Cạnh nhau":
        fig.add_bar(y=g.index, x=g.n, name="Tổng", orientation="h", marker_color=LIGHT)
        fig.add_bar(y=g.index, x=g.hi, name=NAMES[HI], orientation="h", marker_color=GREEN)
    else:
        fig.add_bar(y=g.index, x=g.hi, name=NAMES[HI], orientation="h", marker_color=GREEN)
        fig.add_bar(y=g.index, x=g.n - g.hi, name="Các cụm khác", orientation="h", marker_color=LIGHT)
        fig.update_layout(barmode="stack")
    fig.update_yaxes(tickfont=dict(size=11), gridcolor="rgba(0,0,0,0)")
    chart(fig, 290)

# ------------------------------- PHÂN CỤM -----------------------------------
anchor("phan-cum")
SY = SC[SC.year == Y].sort_values("score", ascending=False)
c3, c4, c5 = st.columns([1, 1, 1.2])
with c3, st.container(key="card_top5"):
    title(f"Top 5 điểm rủi ro cao nhất ({Y} → {Y + 1})")
    if SY.empty:
        st.markdown(f'<p class="nt">Chưa có điểm cho năm {Y}: năm đầu tiên chỉ dùng để huấn luyện.</p>',
                    unsafe_allow_html=True)
    else:
        st.markdown("".join(f'<div class="br" title="{r.company}"><span class="bn">{r.ticker}</span><div class="bt">'
                            f'<i style="width:{r.score * 100:.0f}%"></i><b class="{"w" if r.score > .8 else ""}">'
                            f'{pc(r.score, 0)}</b></div></div>'
                            for r in SY.head(5).itertuples()), unsafe_allow_html=True)
    st.markdown('<p class="nt">Điểm dùng để xếp hạng, không phải xác suất thật.</p>', unsafe_allow_html=True)

with c4, st.container(key="card_donut"):
    title(f"Cơ cấu cụm ({Y})")
    g = cur.groupby("Cluster").size().reindex(list(NAMES), fill_value=0)
    fig = go.Figure(go.Pie(labels=[NAMES[k] for k in g.index], values=g.values, hole=.58, sort=False,
                           marker=dict(colors=[COLOR[k] for k in g.index]), textinfo="percent"))
    chart(fig, 300)

with c5, st.container(key="card_dr"):
    title("Nợ/Tổng tài sản trung vị theo ngành (so năm trước)")
    g = cur.groupby("icb2").DR.median().sort_values().tail(8)
    gp = prev.groupby("icb2").DR.median().reindex(g.index)
    fig = go.Figure()
    fig.add_bar(y=g.index, x=gp * 100, name=f"{Y - 1}", orientation="h", marker_color=PALE)
    fig.add_bar(y=g.index, x=g * 100, name=f"{Y}", orientation="h", marker_color=GREEN)
    fig.update_xaxes(ticksuffix="%", gridcolor="#e5e7eb")
    fig.update_yaxes(tickfont=dict(size=11), gridcolor="rgba(0,0,0,0)")
    chart(fig, 300)

with st.container(key="card_kmeans"):
    title(f"Chọn số cụm và đặc điểm từng cụm (K = {M['K']})")
    k1, k2 = st.columns([1, 1.7])
    with k1:
        ks = D["ksel"]
        fig = go.Figure()
        fig.add_scatter(x=ks.K, y=ks.Silhouette, name="Silhouette", mode="lines+markers", line=dict(color=GREEN, width=3))
        fig.add_scatter(x=ks.K, y=ks.Inertia, name="Inertia (Elbow)", yaxis="y2", mode="lines+markers",
                        line=dict(color=RED, dash="dash"))
        fig.add_vline(x=M["K"], line=dict(color="#6b7a90", dash="dot"))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False), xaxis=dict(dtick=1, title="K"))
        chart(fig, 280)
    with k2:
        pr = D["prof"].rename(columns={"ten_cum": "Cụm", "so_quan_sat": "Số quan sát", "ty_le_rui_ro_nam_sau": "Rủi ro năm sau"})
        st.dataframe(pr.drop(columns="Cluster"), hide_index=True, width="stretch", column_config={
            **{c: st.column_config.NumberColumn(c, format="%.2f") for c in ["SIZE", "CR", "ICR", "ATO", "CASH"]},
            **{c: st.column_config.NumberColumn(c, format="percent") for c in ["DR", "ROA", "OPM", "CFO_TL", "Rủi ro năm sau"]}})
        st.markdown('<p class="nt">Trung vị của toàn mẫu 2020–2025. Dữ liệu được cắt ngoại lệ ở phân vị 1%/99% và chuẩn hóa '
                    'trước khi phân cụm; tên cụm đặt theo các chỉ tiêu lệch nhiều nhất so với trung bình.</p>',
                    unsafe_allow_html=True)

# ------------------------------- CẢNH BÁO -----------------------------------
anchor("canh-bao")
c6, c7 = st.columns([1, 1.6])
with c6, st.container(key="card_rate"):
    lab = A[A.Risk.notna()]
    ly = sorted(lab.year.unique())
    r_all = lab.groupby("year").Risk.mean().reindex(ly) * 100
    r_hi = lab[lab.Cluster == HI].groupby("year").Risk.mean().reindex(ly) * 100
    d5 = delta(r_all.iloc[-1] / 100, r_all.iloc[-2] / 100, inverse=True, pp=True) if len(ly) > 1 else None
    title("Tỷ lệ rủi ro năm sau theo năm", d5)
    fig = go.Figure()
    fig.add_scatter(x=ly, y=r_all, name="Tất cả doanh nghiệp", mode="lines+markers", fill="tozeroy",
                    fillcolor="rgba(21,101,168,.12)", line=dict(color=GREEN, width=3, shape="spline"))
    fig.add_scatter(x=ly, y=r_hi, name=NAMES[HI], mode="lines+markers", line=dict(color=RED, width=2, dash="dash", shape="spline"))
    fig.update_layout(yaxis=dict(ticksuffix="%"), xaxis=dict(tickmode="array", tickvals=ly), hovermode="x unified")
    chart(fig, 330)
    st.markdown('<p class="nt">Năm t = tỷ lệ doanh nghiệp năm t có từ '
                f'{M["risk_min_flags"]}/3 dấu hiệu (vốn chủ âm, lỗ sau thuế, dòng tiền kinh doanh âm) vào năm t+1.</p>',
                unsafe_allow_html=True)

with c7, st.container(key="card_rank"):
    title(f"Xếp hạng điểm rủi ro: báo cáo {Y} → dự báo {Y + 1}")
    if SY.empty:
        st.info(f"Năm {Y} chưa có điểm. Chọn năm từ {S.year.min()} trở đi.")
    else:
        t = SY.assign(muc=np.select([SY.percentile >= .9, SY.percentile >= .7], ["Cao", "Trung bình"], "Thấp"),
                      thuc_te=SY.actual.map({1.0: "Có", 0.0: "Không"}).fillna("Chưa biết"))
        show = t[["ticker", "score", "muc", "thuc_te", "company", "icb2", "exchange", "cum"]].head(150)
        st.dataframe(show, hide_index=True, height=360, width="stretch", column_config={
            "ticker": "Mã", "company": "Công ty", "icb2": "Ngành", "exchange": "Sàn", "cum": "Cụm",
            "score": st.column_config.ProgressColumn("Điểm", min_value=0, max_value=1, format="%.2f"),
            "muc": "Mức", "thuc_te": f"Thực tế {Y + 1}"})
        if t.actual.notna().any():
            k = max(1, round(len(t) * M["top_share"]))
            top = t.head(k)
            base, hit = t.actual.mean(), top.actual.mean()
            caught = top.actual.sum() / max(t.actual.sum(), 1)
            st.markdown(f'<p class="nt">Kiểm tra ngoài mẫu: trong {int(M["top_share"] * 100)}% điểm cao nhất ({k} DN), '
                        f'<b>{pc(hit)}</b> thực sự rủi ro năm {Y + 1} (bình quân {pc(base)}), bắt được '
                        f'<b>{pc(caught, 0)}</b> số ca rủi ro.</p>', unsafe_allow_html=True)
        else:
            st.markdown(f'<p class="nt">Dự báo cho {Y + 1}, chưa kiểm chứng. Mức: Cao = top 10%, Trung bình = top 10–30% '
                        'trong năm.</p>', unsafe_allow_html=True)
        st.download_button("Tải bảng xếp hạng (CSV)", t.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"xep_hang_rui_ro_{Y}_{Y + 1}.csv", mime="text/csv")

# ------------------------------- MÔ HÌNH ------------------------------------
anchor("mo-hinh")
cm = D["cmp"]
models = list(dict.fromkeys(cm.mo_hinh))
c8, c9 = st.columns([1, 1.3])
with c8, st.container(key="card_auc"):
    title("ROC-AUC theo năm kiểm tra")
    fig = go.Figure()
    for i, mn in enumerate(models):
        g = cm[cm.mo_hinh == mn]
        fig.add_bar(x=[f"{a}→{b}" for a, b in zip(g.nam_dau_vao, g.du_bao_nam)], y=g.ROC_AUC, name=mn,
                    marker_color=[LIGHT, RED, GREEN][i % 3], hovertemplate="%{y:.3f}<extra>" + mn + "</extra>")
    fig.add_hline(y=0.5, line=dict(color="#6b7a90", dash="dot"))
    fig.update_layout(yaxis=dict(range=[0.4, 1]), bargap=0.25)
    chart(fig, 320)

with c9, st.container(key="card_cmp"):
    title("So sánh 3 mô hình (huấn luyện các năm trước, kiểm tra năm sau)")
    t = cm.assign(nam=cm.nam_dau_vao.astype(str) + " → " + cm.du_bao_nam.astype(str))
    st.dataframe(t[["nam", "mo_hinh", "so_rui_ro", "ROC_AUC", "PR_AUC", "Recall_top20", "Precision_top20", "ghi_chu"]],
                 hide_index=True, height=320, width="stretch", column_config={
                     "nam": "Năm", "mo_hinh": "Mô hình", "so_rui_ro": "Số ca rủi ro",
                     "ROC_AUC": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
                     "PR_AUC": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
                     "Recall_top20": st.column_config.NumberColumn("Recall top 20%", format="%.3f"),
                     "Precision_top20": st.column_config.NumberColumn("Precision top 20%", format="%.3f"),
                     "ghi_chu": "Ghi chú"})
    avg = cm.groupby("mo_hinh")[["ROC_AUC", "PR_AUC"]].mean().reindex(models)
    st.markdown('<p class="nt">Bình quân các năm: ' + "; ".join(
        f"{m} ROC-AUC {num(r.ROC_AUC, 3)}, PR-AUC {num(r.PR_AUC, 3)}" for m, r in avg.iterrows()) + ".</p>",
                unsafe_allow_html=True)

c10, c11 = st.columns(2)
with c10, st.container(key="card_coef"):
    title("Chiều tác động: hệ số Logistic chuẩn hóa (CI 95% bootstrap)")
    cf = D["coef"].sort_values("he_so_1SD")
    fig = go.Figure(go.Scatter(
        x=cf.he_so_1SD, y=cf.bien, mode="markers", marker=dict(size=11, color=np.where(cf.y_nghia_95 == "có", GREEN, LIGHT)),
        error_x=dict(type="data", symmetric=False, array=cf.ci_cao - cf.he_so_1SD, arrayminus=cf.he_so_1SD - cf.ci_thap,
                     color="#6b7a90"),
        customdata=np.stack([cf.dau_gia_thuyet.fillna(""), cf.so_voi_gia_thuyet.fillna(""), cf.y_nghia_95], axis=1),
        hovertemplate="%{y}: %{x:.3f}<br>Giả thuyết %{customdata[0]} → %{customdata[1]}<br>Ý nghĩa 95%: %{customdata[2]}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color="#6b7a90", dash="dot"))
    chart(fig, 330, legend=False)
    st.markdown('<p class="nt">Hệ số &gt; 0: tăng 1 độ lệch chuẩn làm tăng khả năng rủi ro năm sau. '
                'Chấm đậm = có ý nghĩa 95% (khoảng tin cậy không chứa 0).</p>', unsafe_allow_html=True)

with c11, st.container(key="card_imp"):
    im = D["imp"].sort_values("giam_PR_AUC")
    title(f"Độ quan trọng hoán vị ({im.mo_hinh.iloc[0]}, năm kiểm tra {im.nam_kiem_tra.iloc[0]})")
    fig = go.Figure(go.Bar(x=im.giam_PR_AUC, y=im.bien, orientation="h",
                           marker_color=np.where(im.giam_PR_AUC > 0, GREEN, LIGHT),
                           error_x=dict(type="data", array=im.do_lech, color="#6b7a90"),
                           hovertemplate="%{y}: PR-AUC giảm %{x:.4f}<extra></extra>"))
    chart(fig, 330, legend=False)
    st.markdown('<p class="nt">PR-AUC giảm bao nhiêu khi xáo trộn ngẫu nhiên biến đó; càng lớn thì mô hình càng dựa vào biến.</p>',
                unsafe_allow_html=True)

with st.container(key="card_more"):
    e1, e2, e3 = st.tabs(["Độ nhạy của nhãn rủi ro", "Làm sạch dữ liệu", "Sai lệch người sống sót"])
    with e1:
        sn = D["sens"].assign(nam=lambda d: d.nam_dau_vao.astype(str) + " → " + d.du_bao_nam.astype(str))
        piv = sn.pivot_table(index=["nguong", "nam"], columns="mo_hinh", values="ROC_AUC").reindex(columns=models)
        cnt = sn.groupby(["nguong", "nam"]).so_rui_ro.first()
        st.dataframe(piv.assign(**{"Số ca rủi ro": cnt}).reset_index().rename(columns={"nguong": "Ngưỡng", "nam": "Năm"}),
                     hide_index=True, width="stretch",
                     column_config={m: st.column_config.NumberColumn(m, format="%.3f") for m in models})
        st.markdown('<p class="nt">ROC-AUC khi đổi định nghĩa rủi ro: ≥1, ≥2 hoặc cả 3 dấu hiệu ở năm sau. '
                    'Năm có dưới 10 ca rủi ro cho kết quả kém tin cậy.</p>', unsafe_allow_html=True)
    with e2:
        st.dataframe(D["clean"].rename(columns={"buoc": "Bước", "gia_tri": "Giá trị"}), hide_index=True, width="stretch")
    with e3:
        st.dataframe(D["surv"].rename(columns={"year": "Năm", "firm_years": "Số DN", "khong_co_nam_sau": "Không có năm sau",
                                               "trong_do_dang_rui_ro": "Trong đó đang rủi ro"}), hide_index=True, width="stretch")
        st.markdown('<p class="nt">Doanh nghiệp biến mất khỏi dữ liệu năm sau không gán được nhãn. Thư viện '
                    'vnfinancialdata chỉ có mã đang niêm yết HOSE/HNX nên các mã đã hủy niêm yết hoặc chuyển xuống UPCoM '
                    '(thường là doanh nghiệp đang suy giảm) không có trong mẫu: tỷ lệ rủi ro thấp hơn thực tế.</p>',
                    unsafe_allow_html=True)
