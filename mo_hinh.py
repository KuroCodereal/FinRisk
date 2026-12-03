"""
BƯỚC 2 - Phân cụm K-means, dự báo nhãn suy giảm năm sau, so sánh 3 mô hình, chấm điểm rủi ro.

    python mo_hinh.py          (chạy sau du_lieu.py)

- K-means: cắt ngoại lệ ở phân vị 1%/99%, điền trung vị, chuẩn hóa; chọn K bằng Elbow + Silhouette
  (Rousseeuw 1987); đặt tên từng cụm theo đặc điểm nổi bật.
- 3 mô hình, đánh giá mở rộng dần theo thời gian (train mọi năm < T, test năm T):
  quy tắc đơn giản "năm nay rủi ro thì năm sau vẫn rủi ro", Logistic (Ohlson 1980), XGBoost.
- Chiều tác động của biến (Logistic chuẩn hóa + CI bootstrap), độ quan trọng hoán vị,
  độ nhạy nhãn 1/3-2/3-3/3, chấm điểm năm cuối cho năm kế tiếp.
Kết quả ở OUT_DIR, dashboard (app.py) đọc từ đây.
"""
import json
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from du_lieu import FEATURES, OUT_DIR, RISK_MIN_FLAGS

warnings.filterwarnings("ignore")

# ----------------------------- CẤU HÌNH -------------------------------------
K_RANGE = range(2, 8)
MIN_K = 3               # K=2 chỉ chia đôi mẫu, không đủ để mô tả nhóm
SIL_TOL = 0.01          # chọn K nhỏ nhất (>= MIN_K) có Silhouette cách mức cao nhất <= SIL_TOL
FINAL_K = None          # điền số để ép K sau khi xem kmeans.png
SEED = 42
TOP_SHARE = 0.20        # Recall/Precision trong nhóm 20% điểm cao nhất
N_BOOT = 200
EXPECTED = {"DR": "+", "ROA": "-", "OPM": "-", "ICR": "-", "CFO_TL": "-", "CR": "-", "CASH": "-"}
# ----------------------------------------------------------------------------

PHRASE = {  # (biến, dấu) -> mô tả cụm
    ("DR", 1): "Nợ cao", ("DR", -1): "Ít nợ",
    ("ROA", -1): "thua lỗ", ("ROA", 1): "sinh lời cao",
    ("OPM", -1): "biên lãi âm", ("OPM", 1): "biên lãi cao",
    ("CR", 1): "thanh khoản mạnh", ("CR", -1): "thanh khoản yếu",
    ("CASH", 1): "thanh khoản mạnh", ("CASH", -1): "thanh khoản yếu",
    ("ATO", 1): "vòng quay tài sản cao", ("ATO", -1): "vòng quay tài sản thấp",
    ("SIZE", 1): "quy mô lớn", ("SIZE", -1): "quy mô nhỏ",
    ("ICR", 1): "trả lãi tốt", ("ICR", -1): "khó trả lãi",
    ("CFO_TL", 1): "dòng tiền mạnh", ("CFO_TL", -1): "dòng tiền yếu",
}


def clip(df, ref):
    return df.clip(ref.quantile(.01), ref.quantile(.99), axis=1)


# ------------------------------- K-MEANS ------------------------------------
def name_clusters(centers):
    names = {}
    for k, row in centers.iterrows():
        top = row.abs().sort_values(ascending=False)
        words = []
        for f in top.index:
            if abs(row[f]) < 0.5 or len(words) == 2:
                break
            w = PHRASE[(f, int(np.sign(row[f])))]
            if w.lower() not in [x.lower() for x in words]:
                words.append(w)
        n = ", ".join(words) if words else "Trung bình"
        names[int(k)] = n[0].upper() + n[1:]
    seen = {}
    for k, n in names.items():                       # tránh trùng tên
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[k] = f"{n} ({k})"
    return names


def run_kmeans(panel):
    X = clip(panel[FEATURES], panel[FEATURES])
    Xs = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    sel = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Xs)
        sel.append((k, km.inertia_, silhouette_score(Xs, km.labels_)))
    sel = pd.DataFrame(sel, columns=["K", "Inertia", "Silhouette"])
    cand = sel[sel.K >= MIN_K]
    k = FINAL_K or int(cand[cand.Silhouette >= cand.Silhouette.max() - SIL_TOL].K.min())
    km = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(Xs)
    panel["Cluster"] = km.labels_
    centers = pd.DataFrame(km.cluster_centers_, columns=FEATURES)
    names = name_clusters(centers)
    prof = panel.groupby("Cluster")[FEATURES].median()
    prof.insert(0, "ten_cum", prof.index.map(names))
    prof["so_quan_sat"] = panel.groupby("Cluster").size()
    prof["ty_le_rui_ro_nam_sau"] = panel.groupby("Cluster").Risk.mean()
    hi = int(prof.ty_le_rui_ro_nam_sau.idxmax())     # cụm có tỷ lệ rủi ro năm sau cao nhất

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(sel.K, sel.Inertia, "o-"); ax[0].set_title("Elbow"); ax[0].set_xlabel("K")
    ax[1].plot(sel.K, sel.Silhouette, "o-"); ax[1].set_title("Silhouette"); ax[1].set_xlabel("K")
    pc = PCA(2, random_state=SEED).fit_transform(Xs)
    ax[2].scatter(pc[:, 0], pc[:, 1], c=panel.Cluster, s=5, alpha=.5, cmap="tab10")
    ax[2].set_title(f"K-means, K={k} (chiếu PCA)")
    fig.tight_layout(); fig.savefig(f"{OUT_DIR}/kmeans.png", dpi=150); plt.close(fig)
    sel.to_csv(f"{OUT_DIR}/kmeans_chon_k.csv", index=False, encoding="utf-8-sig")
    prof.round(4).to_csv(f"{OUT_DIR}/dac_diem_cum.csv", encoding="utf-8-sig")
    print("\nChọn K:\n", sel.round(4).to_string(index=False))
    print(f"\nK = {k}. Đặc điểm từng cụm (trung vị):\n", prof.round(3).to_string())
    return panel, names, hi, k


# ------------------------------ MÔ HÌNH -------------------------------------
def make_xgb(pos_weight):
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=400, max_depth=3, learning_rate=0.03, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=3, reg_lambda=3,
                             scale_pos_weight=pos_weight, eval_metric="logloss",
                             random_state=SEED, n_jobs=-1), "XGBoost"
    except ImportError:
        print("CẢNH BÁO: chưa cài xgboost -> dùng HistGradientBoosting thay thế (pip install xgboost)")
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                              class_weight="balanced", random_state=SEED), "GradBoost (thay thế)"


def top_metrics(y, s, share=TOP_SHARE):
    k = max(1, int(round(len(y) * share)))
    idx = np.argsort(-s, kind="stable")[:k]
    return y[idx].sum() / max(y.sum(), 1), y[idx].sum() / k


def logistic():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


def evaluate(panel, label="Risk", keep_preds=False):
    """Mở rộng dần: huấn luyện trên mọi năm có nhãn < T, kiểm tra trên năm T."""
    lab = panel[panel[label].notna()]
    rows, preds, name = [], [], None
    for T in sorted(lab.year.unique())[1:]:
        tr, te = lab[lab.year < T], lab[lab.year == T]
        ytr, yte = tr[label].values, te[label].values
        if yte.sum() == 0 or ytr.sum() == 0:
            continue
        scores = {"Quy tắc đơn giản": te.flags_now.fillna(0).values - te.ROA.fillna(0).rank(pct=True).values * 1e-3}
        lr = logistic().fit(clip(tr[FEATURES], tr[FEATURES]), ytr)
        scores["Logistic"] = lr.predict_proba(clip(te[FEATURES], tr[FEATURES]))[:, 1]
        m, name = make_xgb((len(ytr) - ytr.sum()) / max(ytr.sum(), 1))
        scores[name] = m.fit(tr[FEATURES], ytr).predict_proba(te[FEATURES])[:, 1]
        for mn, s in scores.items():
            rec, prec = top_metrics(yte, s)
            rows.append({"nam_dau_vao": T, "du_bao_nam": T + 1, "mo_hinh": mn, "n": len(yte),
                         "so_rui_ro": int(yte.sum()), "ROC_AUC": roc_auc_score(yte, s),
                         "PR_AUC": average_precision_score(yte, s),
                         "Recall_top20": rec, "Precision_top20": prec,
                         "ghi_chu": "ít ca rủi ro (<10), kém tin cậy" if yte.sum() < 10 else ""})
        if keep_preds:
            preds.append(te[["ticker", "year"]].assign(score=scores[name], actual=yte, kind="Kiểm tra ngoài mẫu"))
    out = pd.DataFrame(rows)
    return (out, name, pd.concat(preds) if preds else None) if keep_preds else (out, name)


def drivers(panel):
    lab = panel[panel.Risk.notna()]
    X, y = clip(lab[FEATURES], lab[FEATURES]), lab.Risk.values
    fit = lambda Xs, ys: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       LogisticRegression(max_iter=2000)).fit(Xs, ys)[-1].coef_[0]
    coef = pd.DataFrame({"bien": FEATURES, "he_so_1SD": fit(X, y)})
    rng = np.random.default_rng(SEED)
    boots = np.array([fit(X.iloc[i], y[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(N_BOOT))])
    coef["ci_thap"], coef["ci_cao"] = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
    coef["y_nghia_95"] = np.where((coef.ci_thap > 0) | (coef.ci_cao < 0), "có", "không")
    coef["dau_quan_sat"] = np.where(coef.he_so_1SD > 0, "+", "-")
    coef["dau_gia_thuyet"] = coef.bien.map(EXPECTED).fillna("")
    coef["so_voi_gia_thuyet"] = np.where(coef.dau_gia_thuyet == "", "",
                                         np.where(coef.dau_gia_thuyet == coef.dau_quan_sat, "khớp dấu", "ngược dấu"))
    T = lab.year.max()
    tr, te = lab[lab.year < T], lab[lab.year == T]
    m, name = make_xgb((len(tr) - tr.Risk.sum()) / max(tr.Risk.sum(), 1))
    m.fit(tr[FEATURES], tr.Risk)
    pi = permutation_importance(m, te[FEATURES], te.Risk, scoring="average_precision", n_repeats=10, random_state=SEED)
    imp = pd.DataFrame({"bien": FEATURES, "giam_PR_AUC": pi.importances_mean, "do_lech": pi.importances_std}) \
        .sort_values("giam_PR_AUC", ascending=False)
    imp["mo_hinh"], imp["nam_kiem_tra"] = name, T
    return coef, imp


def sensitivity(panel):
    out = []
    for k in (1, 2, 3):
        p = panel.copy()
        p["Risk_k"] = np.where(p.flags_next.notna(), (p.flags_next >= k).astype(float), np.nan)
        r, _ = evaluate(p, label="Risk_k")
        out.append(r.assign(nguong=f"{k}/3"))
    return pd.concat(out, ignore_index=True)


def main():
    panel = pd.read_csv(f"{OUT_DIR}/panel.csv", encoding="utf-8-sig")
    panel, names, hi, k = run_kmeans(panel)

    res, main_name, oos = evaluate(panel, keep_preds=True)
    print("\nSo sánh mô hình (kiểm tra theo thời gian):\n", res.round(3).to_string(index=False))
    coef, imp = drivers(panel)
    print("\nHệ số Logistic chuẩn hóa (CI 95% bootstrap):\n", coef.round(3).to_string(index=False))
    print("\nĐộ quan trọng hoán vị:\n", imp.round(4).to_string(index=False))
    sens = sensitivity(panel)
    print("\nĐộ nhạy theo ngưỡng nhãn:\n", sens[sens.mo_hinh == main_name].round(3).to_string(index=False))

    # chấm điểm năm cuối (chưa có nhãn) bằng mô hình học trên MỌI năm có nhãn
    lab = panel[panel.Risk.notna()]
    last = int(panel.year.max())
    final, _ = make_xgb((len(lab) - lab.Risk.sum()) / max(lab.Risk.sum(), 1))
    final.fit(lab[FEATURES], lab.Risk)
    cur = panel[panel.year == last]
    fut = cur[["ticker", "year"]].assign(score=final.predict_proba(cur[FEATURES])[:, 1], actual=np.nan, kind="Dự báo")
    info = panel[["ticker", "year", "company", "exchange", "icb2", "Cluster"]]
    scores = pd.concat([oos, fut]).merge(info, on=["ticker", "year"])
    scores["target_year"] = scores.year + 1
    scores["percentile"] = scores.groupby("year").score.rank(pct=True)
    scores = scores.sort_values(["year", "score"], ascending=[True, False])

    panel.to_csv(f"{OUT_DIR}/panel_cum.csv", index=False, encoding="utf-8-sig")
    res.to_csv(f"{OUT_DIR}/so_sanh_mo_hinh.csv", index=False, encoding="utf-8-sig")
    coef.to_csv(f"{OUT_DIR}/he_so_logistic.csv", index=False, encoding="utf-8-sig")
    imp.to_csv(f"{OUT_DIR}/do_quan_trong.csv", index=False, encoding="utf-8-sig")
    sens.to_csv(f"{OUT_DIR}/do_nhay_nhan.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(f"{OUT_DIR}/diem_rui_ro.csv", index=False, encoding="utf-8-sig")
    scores[scores.year == last].to_csv(f"{OUT_DIR}/diem_rui_ro_{last + 1}.csv", index=False, encoding="utf-8-sig")
    meta = json.load(open(f"{OUT_DIR}/meta_du_lieu.json", encoding="utf-8"))
    meta.update({"K": k, "cluster_names": names, "high_risk_cluster": hi, "main_model": main_name,
                 "score_year": last + 1, "top_share": TOP_SHARE})
    json.dump(meta, open(f"{OUT_DIR}/meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nĐã chấm điểm {len(fut)} doanh nghiệp cho năm {last + 1}. Bước tiếp: streamlit run app.py")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
