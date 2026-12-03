"""
Pipeline unificado e reprodutível de execução dos experimentos do TCC (HE-UFPel).
Executa todas as análises em uma única rodada sobre dataset_anonimizado.csv e
dataset_estruturado_tcc.csv, salvando resultados_completos.json para geração
automática das tabelas LaTeX e conferência das figuras.
"""

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import sys
import re
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
import sklearn
import xgboost as xgb
import shap

from sklearn.model_selection import (
    GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV,
    cross_val_predict, cross_val_score, StratifiedKFold, train_test_split
)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    recall_score, f1_score, roc_curve, precision_recall_curve
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, BASE_DIR)
from preparar_dataset import CHARLSON_CATEGORIAS_QUAN_2005, extrair_cids

PATH_ANON = os.path.join(BASE_DIR, "dataset", "dataset_anonimizado.csv")
PATH_EST = os.path.join(BASE_DIR, "dataset", "dataset_estruturado_tcc.csv")
OUT_JSON = os.path.join(os.path.dirname(__file__), "resultados_completos.json")


def compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def fast_delong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]
    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = compute_midrank(positive_examples[r, :])
        ty[r, :] = compute_midrank(negative_examples[r, :])
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true, y_pred1, y_pred2):
    y_true = np.asarray(y_true)
    order = np.argsort(-y_true)
    m = int(y_true[order].sum())
    preds = np.vstack([np.asarray(y_pred1)[order], np.asarray(y_pred2)[order]])
    aucs, cov = fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    z = diff / np.sqrt(var)
    p = float(2 * stats.norm.sf(abs(z)))
    return float(aucs[0]), float(aucs[1]), diff, p


def grouped_bootstrap_auc(y_true, y_proba, groups, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_proba)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    n_g = inv.max() + 1
    g_idx = [np.where(inv == i)[0] for i in range(n_g)]
    scores = []
    for _ in range(n_boot):
        chosen = rng.randint(0, n_g, size=n_g)
        idx = np.concatenate([g_idx[c] for c in chosen])
        yb = y_arr[idx]
        if yb.min() == yb.max():
            continue
        scores.append(roc_auc_score(yb, p_arr[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def grouped_bootstrap_diff(y_true, p1, p2, groups, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    y_arr = np.asarray(y_true)
    p1_arr = np.asarray(p1)
    p2_arr = np.asarray(p2)
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    n_g = inv.max() + 1
    g_idx = [np.where(inv == i)[0] for i in range(n_g)]
    diffs = []
    for _ in range(n_boot):
        chosen = rng.randint(0, n_g, size=n_g)
        idx = np.concatenate([g_idx[c] for c in chosen])
        yb = y_arr[idx]
        if yb.min() == yb.max():
            continue
        diffs.append(roc_auc_score(yb, p1_arr[idx]) - roc_auc_score(yb, p2_arr[idx]))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def selecionar_limiar(y_train, y_proba_cv, recall_alvo=0.60):
    limiares = np.linspace(0.05, 0.95, 181)
    melhor_limiar_f1 = 0.50
    melhor_f1 = -1.0
    limiar_clinico = None
    melhor_f1_clinico = -1.0
    for t in limiares:
        preds = (y_proba_cv >= t).astype(int)
        rec = recall_score(y_train, preds, zero_division=0)
        f1 = f1_score(y_train, preds, zero_division=0)
        if f1 > melhor_f1:
            melhor_f1 = f1
            melhor_limiar_f1 = t
        if rec >= recall_alvo and f1 > melhor_f1_clinico:
            melhor_f1_clinico = f1
            limiar_clinico = t
    return float(limiar_clinico if limiar_clinico is not None else melhor_limiar_f1)


def build_preproc(cols_df):
    num_cols = cols_df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = cols_df.select_dtypes(include=["object", "category", "str"]).columns.tolist()
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols))
    return ColumnTransformer(transformers)


def summarize_cohort(df, tr_idx, te_idx):
    def _stats(sub):
        return {
            "n_internacoes": int(len(sub)),
            "n_pacientes": int(sub["prontuario"].nunique()),
            "n_readmissoes": int(sub["alvo_reinternacao_30_dias"].sum()),
            "taxa_readmissao_pct": round(float(sub["alvo_reinternacao_30_dias"].mean() * 100), 2),
            "idade_media": round(float(sub["idade"].mean()), 1),
            "idade_dp": round(float(sub["idade"].std()), 1),
            "idade_mediana": round(float(sub["idade"].median()), 0),
            "idade_q25": round(float(sub["idade"].quantile(0.25)), 0),
            "idade_q75": round(float(sub["idade"].quantile(0.75)), 0),
            "sexo_fem_n": int((sub["sexo"] == "Feminino").sum()),
            "sexo_fem_pct": round(float((sub["sexo"] == "Feminino").mean() * 100), 2),
            "tempo_mediana": round(float(sub["tempo_internacao"].median()), 1),
            "tempo_q25": round(float(sub["tempo_internacao"].quantile(0.25)), 1),
            "tempo_q75": round(float(sub["tempo_internacao"].quantile(0.75)), 1),
            "charlson_media": round(float(sub["escore_charlson"].mean()), 2),
            "charlson_dp": round(float(sub["escore_charlson"].std()), 2),
            "charlson_mediana": round(float(sub["escore_charlson"].median()), 0),
            "charlson_q25": round(float(sub["escore_charlson"].quantile(0.25)), 0),
            "charlson_q75": round(float(sub["escore_charlson"].quantile(0.75)), 0),
            "prev365_media": round(float(sub["numero_internacoes_ultimos_365_dias"].mean()), 2),
            "prev365_dp": round(float(sub["numero_internacoes_ultimos_365_dias"].std()), 2),
            "neoplasia_n": int(sub["Cap_II_Neoplasias"].sum()),
            "neoplasia_pct": round(float(sub["Cap_II_Neoplasias"].mean() * 100), 2),
            "emergencia_n": int(sub["passou_emergencia"].sum()),
            "emergencia_pct": round(float(sub["passou_emergencia"].mean() * 100), 2),
            "uti_n": int(sub["passou_uti"].sum()),
            "uti_pct": round(float(sub["passou_uti"].mean() * 100), 2),
            "cidade2_n": int((sub["endereco_cidade"] == "CIDADE_2").sum()),
            "cidade2_pct": round(float((sub["endereco_cidade"] == "CIDADE_2").mean() * 100), 2),
            "transferidos_n": int((sub["tipo_alta_hospitalar"] == "Transferência para outro hospital").sum()),
            "transferidos_pct": round(float((sub["tipo_alta_hospitalar"] == "Transferência para outro hospital").mean() * 100), 2),
        }

    vc_pac = df["prontuario"].value_counts()
    pac_mult = int((vc_pac > 1).sum())
    int_mult = int(vc_pac[vc_pac > 1].sum())
    missing_cols = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().sum() > 0}
    return {
        "total": _stats(df),
        "treino": _stats(df.iloc[tr_idx]),
        "teste": _stats(df.iloc[te_idx]),
        "pacientes_multiplas_n": pac_mult,
        "pacientes_multiplas_pct": round(pac_mult / df["prontuario"].nunique() * 100, 2),
        "internacoes_multiplas_n": int_mult,
        "internacoes_multiplas_pct": round(int_mult / len(df) * 100, 2),
        "colunas_com_faltantes": missing_cols,
    }


def summarize_cids_and_charlson(df_anon, df_est, te_idx):
    cid_cols = ["cid_primario_internacao", "cid_secundario_internacao", "cid_principal_alta", "cid_secundario_alta"]
    n_total = len(df_anon)
    campos = []
    tot_cids, tot_4, tot_3 = 0, 0, 0
    dot9_count = 0
    for col in cid_cols:
        preenchidos = int(df_anon[col].notna().sum())
        vazios = n_total - preenchidos
        vals = df_anon[col].dropna().astype(str)
        counts_row = [len(re.findall(r"[A-Za-z]\d{2}(?:\.?\d)?", v)) for v in vals]
        cids_col = []
        for v in vals:
            for c in re.findall(r"[A-Za-z]\d{2}(?:\.?\d)?", v):
                cids_col.append(c.upper().replace(".", ""))
        n_4 = sum(1 for c in cids_col if len(c) >= 4)
        n_3 = sum(1 for c in cids_col if len(c) == 3)
        dot9_count += sum(1 for c in cids_col if len(c) >= 4 and c.endswith("9"))
        tot_cids += len(cids_col)
        tot_4 += n_4
        tot_3 += n_3
        campos.append({
            "campo": col,
            "preenchidos": preenchidos,
            "preenchidos_pct": round(preenchidos / n_total * 100, 1),
            "vazios": vazios,
            "vazios_pct": round(vazios / n_total * 100, 1),
            "total_cids": len(cids_col),
            "cids_4dig": n_4,
            "cids_4dig_pct": round(n_4 / len(cids_col) * 100, 1),
            "cids_3dig": n_3,
            "cids_3dig_pct": round(n_3 / len(cids_col) * 100, 1),
            "multi_n": sum(1 for x in counts_row if x > 1),
            "multi_pct": round(sum(1 for x in counts_row if x > 1) / preenchidos * 100, 2),
            "media_por_preenchido": round(float(np.mean(counts_row)), 2),
            "max_por_preenchido": int(max(counts_row)),
        })

    # Charlson naive vs conservative
    todos_cids = df_anon.apply(lambda r: extrair_cids(r, cid_cols), axis=1)
    naive_scores = []
    for cl in todos_cids:
        cids_3 = [c[:3] for c in cl]
        flags = {cat: 0 for cat in CHARLSON_CATEGORIAS_QUAN_2005}
        for c in cids_3:
            for cat, dados in CHARLSON_CATEGORIAS_QUAN_2005.items():
                if any(c.startswith(p[:3]) for p in dados["prefixos"]):
                    flags[cat] = 1
        naive_scores.append(sum(flags[cat] * CHARLSON_CATEGORIAS_QUAN_2005[cat]["peso"] for cat in flags))
    naive_s = pd.Series(naive_scores, index=df_est.index)
    cons_s = df_est["escore_charlson"]
    y_te = df_est["alvo_reinternacao_30_dias"].iloc[te_idx]

    c2 = df_est[df_est["escore_charlson"] == 2]
    c1 = df_est[df_est["escore_charlson"] == 1]
    c3 = df_est[df_est["escore_charlson"] == 3]

    return {
        "campos": campos,
        "total_cids": tot_cids,
        "total_4dig": tot_4,
        "total_4dig_pct": round(tot_4 / tot_cids * 100, 2),
        "total_3dig": tot_3,
        "total_3dig_pct": round(tot_3 / tot_cids * 100, 2),
        "dot9_n": dot9_count,
        "dot9_pct": round(dot9_count / tot_4 * 100, 2),
        "charlson_naive_mean": round(float(naive_s.mean()), 3),
        "charlson_cons_mean": round(float(cons_s.mean()), 3),
        "charlson_alteradas_n": int((naive_s != cons_s).sum()),
        "charlson_alteradas_pct": round(float((naive_s != cons_s).mean() * 100), 2),
        "charlson_naive_auc_test": round(float(roc_auc_score(y_te, naive_s.iloc[te_idx])), 4),
        "charlson_cons_auc_test": round(float(roc_auc_score(y_te, cons_s.iloc[te_idx])), 4),
        "charlson_strata": {
            "score_1": {"n": int(len(c1)), "readm_pct": round(float(c1["alvo_reinternacao_30_dias"].mean() * 100), 2), "cap2_pct": round(float(c1["Cap_II_Neoplasias"].mean() * 100), 1)},
            "score_2": {"n": int(len(c2)), "readm_pct": round(float(c2["alvo_reinternacao_30_dias"].mean() * 100), 2), "cap2_pct": round(float(c2["Cap_II_Neoplasias"].mean() * 100), 1)},
            "score_3": {"n": int(len(c3)), "readm_pct": round(float(c3["alvo_reinternacao_30_dias"].mean() * 100), 2), "cap2_pct": round(float(c3["Cap_II_Neoplasias"].mean() * 100), 1)},
        }
    }


def main():
    print("Iniciando pipeline unificado...", flush=True)
    df_anon = pd.read_csv(PATH_ANON, sep=";", encoding="utf-8")
    df_est = pd.read_csv(PATH_EST, sep=";", encoding="utf-8")

    X = df_est.drop(columns=["alvo_reinternacao_30_dias", "prontuario"])
    y = df_est["alvo_reinternacao_30_dias"]
    groups = df_est["prontuario"]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, te_idx = next(gss.split(X, y, groups=groups))
    X_tr, X_te = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
    y_tr, y_te = y.iloc[tr_idx].copy(), y.iloc[te_idx].copy()
    g_tr, g_te = groups.iloc[tr_idx], groups.iloc[te_idx]
    sgkf = StratifiedGroupKFold(n_splits=5)
    ratio = float((y_tr == 0).sum() / (y_tr == 1).sum())

    # 1. Cohort & CIDs
    cohort_info = summarize_cohort(df_est, tr_idx, te_idx)
    cid_info = summarize_cids_and_charlson(df_anon, df_est, te_idx)

    # 2. Raw OHE Baseline
    print("Executando Baseline Bruto (OHE)...", flush=True)
    drop_leak = ["codigo_internacao", "codigo_reinternacao_30_dias", "data_reinternacao_30_dias", "data_admissao", "data_alta", "leito_internacao", "leito_alta", "descricao_procedimentos"]
    df_raw = df_anon.drop(columns=[c for c in drop_leak if c in df_anon.columns]).copy()
    for col in ["cid_primario_internacao", "cid_secundario_internacao", "cid_principal_alta", "cid_secundario_alta"]:
        df_raw[col] = df_raw[col].fillna("").astype(str).str.upper().apply(lambda x: ",".join(set(re.findall(r"[A-Z]\d{2}", x))))
        flags = df_raw[col].str.get_dummies(sep=",").add_prefix(f"{col}_")
        df_raw = pd.concat([df_raw.drop(columns=[col]), flags], axis=1)
    Xr = df_raw.drop(columns=["alvo_reinternacao_30_dias", "prontuario"])
    yr = df_raw["alvo_reinternacao_30_dias"]
    gr = df_raw["prontuario"]
    Xr_tr, Xr_te = Xr.iloc[tr_idx], Xr.iloc[te_idx]
    yr_tr, yr_te = yr.iloc[tr_idx], yr.iloc[te_idx]
    gr_tr = gr.iloc[tr_idx]
    pre_raw_fit = build_preproc(Xr_tr).fit(Xr_tr)
    n_cols_raw_ohe = int(pre_raw_fit.transform(Xr_tr.iloc[:2]).shape[1])

    raw_res = {"n_colunas_ohe": n_cols_raw_ohe}
    for mname, est, grid in [
        ("Regressão Logística", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42), {"clf__C": [0.01, 0.1, 1.0, 10.0]}),
        ("Random Forest", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1), {"clf__n_estimators": [100, 200], "clf__max_depth": [5, 10, None], "clf__min_samples_split": [2, 5]}),
        ("XGBoost", xgb.XGBClassifier(eval_metric="logloss", scale_pos_weight=ratio, random_state=42, n_jobs=1), {"clf__n_estimators": [100, 200], "clf__max_depth": [3, 5], "clf__learning_rate": [0.05, 0.1]}),
    ]:
        gs = GridSearchCV(Pipeline([("pre", build_preproc(Xr_tr)), ("clf", est)]), grid, cv=sgkf, scoring="roc_auc", n_jobs=1)
        gs.fit(Xr_tr, yr_tr, groups=gr_tr)
        best = gs.best_estimator_
        folds = [gs.cv_results_[f"split{i}_test_score"][gs.best_index_] for i in range(5)]
        raw_res[mname] = {
            "train_auc": round(float(roc_auc_score(yr_tr, best.predict_proba(Xr_tr)[:, 1])), 4),
            "cv_mean": round(float(np.mean(folds)), 4),
            "cv_std": round(float(np.std(folds, ddof=0)), 4),
            "test_auc": round(float(roc_auc_score(yr_te, best.predict_proba(Xr_te)[:, 1])), 4),
        }

    # 3. Scenarios 1-4
    cap_cols = [c for c in X.columns if c.startswith("Cap_")]
    charlson_cols = ["escore_charlson"] + [c for c in X.columns if c.startswith("charlson_")]
    base_cols = [c for c in X.columns if c not in cap_cols and c not in charlson_cols]

    lr_grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    rf_grid = {"clf__n_estimators": [100, 200, 500], "clf__max_depth": [None, 5, 10, 20], "clf__min_samples_split": [2, 5, 10]}
    xgb_grid = {"clf__learning_rate": [0.01, 0.05, 0.1], "clf__max_depth": [3, 5, 7], "clf__n_estimators": [100, 200, 300]}

    scenarios_def = [
        ("cenario_1", "1. Sem Diagnósticos", base_cols),
        ("cenario_2", "2. Capítulos OMS", base_cols + cap_cols),
        ("cenario_3", "3. Índice de Charlson", base_cols + charlson_cols),
        ("cenario_4", "4. Completo Integrado", list(X.columns)),
    ]

    scenarios_res = {}
    proba_store = {}
    platt_store = {}
    est_store = {}
    for skey, sname, cols in scenarios_def:
        print(f"Executando {sname} (p={len(cols)})...", flush=True)
        Xtr_s, Xte_s = X_tr[cols], X_te[cols]
        s_out = {"nome": sname, "p": len(cols), "modelos": {}}
        proba_store[skey] = {}
        platt_store[skey] = {}
        est_store[skey] = {}
        for mname, est, grid in [
            ("Regressão Logística", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42), lr_grid),
            ("Random Forest", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1), rf_grid),
            ("XGBoost", xgb.XGBClassifier(eval_metric="logloss", scale_pos_weight=ratio, random_state=42, n_jobs=1), xgb_grid),
        ]:
            gs = GridSearchCV(Pipeline([("pre", build_preproc(Xtr_s)), ("clf", est)]), grid, cv=sgkf, scoring="roc_auc", n_jobs=1)
            gs.fit(Xtr_s, y_tr, groups=g_tr)
            folds = [gs.cv_results_[f"split{i}_test_score"][gs.best_index_] for i in range(5)]
            best = gs.best_estimator_
            oof = cross_val_predict(best, Xtr_s, y_tr, cv=sgkf, groups=g_tr, method="predict_proba", n_jobs=1)[:, 1]
            t_star = selecionar_limiar(y_tr, oof, 0.60)
            p_te = best.predict_proba(Xte_s)[:, 1]
            ic_lo, ic_hi = grouped_bootstrap_auc(y_te, p_te, g_te)
            platt = LogisticRegression().fit(oof.reshape(-1, 1), y_tr)
            p_platt = platt.predict_proba(p_te.reshape(-1, 1))[:, 1]
            rec_t = float(recall_score(y_te, (p_te >= t_star).astype(int)))

            # Calibration 5 quantile bins
            pt_raw, pp_raw = calibration_curve(y_te, p_te, n_bins=5, strategy="quantile")
            pt_pl, pp_pl = calibration_curve(y_te, p_platt, n_bins=5, strategy="quantile")

            s_out["modelos"][mname] = {
                "best_params": gs.best_params_,
                "cv_mean": round(float(np.mean(folds)), 4),
                "cv_std": round(float(np.std(folds, ddof=0)), 4),
                "test_auc": round(float(roc_auc_score(y_te, p_te)), 4),
                "test_ic95": [round(ic_lo, 4), round(ic_hi, 4)],
                "test_pr_auc": round(float(average_precision_score(y_te, p_te)), 4),
                "t_star": round(t_star, 3),
                "sensibilidade_t_star_pct": round(rec_t * 100, 2),
                "brier_raw": round(float(brier_score_loss(y_te, p_te)), 4),
                "brier_platt": round(float(brier_score_loss(y_te, p_platt)), 4),
                "mean_raw_prob": round(float(p_te.mean()), 4),
                "mean_platt_prob": round(float(p_platt.mean()), 4),
                "calib_raw_bins": [[round(float(x), 4), round(float(y_), 4)] for x, y_ in zip(pp_raw, pt_raw)],
                "calib_platt_bins": [[round(float(x), 4), round(float(y_), 4)] for x, y_ in zip(pp_pl, pt_pl)],
            }
            proba_store[skey][mname] = p_te
            platt_store[skey][mname] = p_platt
            est_store[skey][mname] = best
        scenarios_res[skey] = s_out

    # Paired DeLong vs Scenario 1
    for skey in ["cenario_2", "cenario_3", "cenario_4"]:
        for mname in ["Regressão Logística", "Random Forest", "XGBoost"]:
            _, _, diff, p = delong_roc_test(y_te, proba_store[skey][mname], proba_store["cenario_1"][mname])
            d_lo, d_hi = grouped_bootstrap_diff(y_te, proba_store[skey][mname], proba_store["cenario_1"][mname], g_te)
            scenarios_res[skey]["modelos"][mname]["delong_vs_c1"] = {
                "diff": round(diff, 4),
                "p": round(p, 4),
                "ic95_diff": [round(d_lo, 4), round(d_hi, 4)],
            }

    # Pairwise DeLong inside Scenario 4
    c4_pairwise = {}
    for a, b in [("Random Forest", "Regressão Logística"), ("XGBoost", "Regressão Logística"), ("Random Forest", "XGBoost")]:
        _, _, diff, p = delong_roc_test(y_te, proba_store["cenario_4"][a], proba_store["cenario_4"][b])
        d_lo, d_hi = grouped_bootstrap_diff(y_te, proba_store["cenario_4"][a], proba_store["cenario_4"][b], g_te)
        c4_pairwise[f"{a} vs {b}"] = {"diff": round(diff, 4), "p": round(p, 4), "ic95_diff": [round(d_lo, 4), round(d_hi, 4)]}

    # 4. LACE approximated + LR (4 LACE vars)
    def _lace_L(d):
        if d < 1: return 0
        elif d < 2: return 1
        elif d < 3: return 2
        elif d < 4: return 3
        elif d <= 6: return 4
        elif d <= 13: return 5
        else: return 7

    med_los = X_tr["tempo_internacao"].median()
    L_te = X_te["tempo_internacao"].fillna(med_los).apply(_lace_L)
    A_te = np.where(X_te["passou_emergencia"] == 1, 3, 0)
    C_te = np.where(X_te["escore_charlson"] >= 4, 5, X_te["escore_charlson"])
    E_te = np.minimum(X_te["numero_internacoes_ultimos_365_dias"], 4)
    lace_te = (L_te + A_te + C_te + E_te).astype(float)
    lace_ic = grouped_bootstrap_auc(y_te, lace_te, g_te)

    # LR with only the 4 LACE variables
    lace_cols = ["tempo_internacao", "passou_emergencia", "escore_charlson", "numero_internacoes_ultimos_365_dias"]
    gs_lr_lace = GridSearchCV(
        Pipeline([("pre", build_preproc(X_tr[lace_cols])), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))]),
        lr_grid, cv=sgkf, scoring="roc_auc", n_jobs=1
    ).fit(X_tr[lace_cols], y_tr, groups=g_tr)
    lr_lace_best = gs_lr_lace.best_estimator_
    lr_lace_folds = [gs_lr_lace.cv_results_[f"split{i}_test_score"][gs_lr_lace.best_index_] for i in range(5)]
    lr_lace_oof = cross_val_predict(lr_lace_best, X_tr[lace_cols], y_tr, cv=sgkf, groups=g_tr, method="predict_proba", n_jobs=1)[:, 1]
    lr_lace_p = lr_lace_best.predict_proba(X_te[lace_cols])[:, 1]
    lr_lace_platt = LogisticRegression().fit(lr_lace_oof.reshape(-1, 1), y_tr).predict_proba(lr_lace_p.reshape(-1, 1))[:, 1]
    lr_lace_ic = grouped_bootstrap_auc(y_te, lr_lace_p, g_te)
    _, _, diff_ll, p_ll = delong_roc_test(y_te, lr_lace_p, lace_te)

    lace_res = {
        "lace_aproximado": {
            "test_auc": round(float(roc_auc_score(y_te, lace_te)), 4),
            "test_ic95": [round(lace_ic[0], 4), round(lace_ic[1], 4)],
            "test_pr_auc": round(float(average_precision_score(y_te, lace_te)), 4),
        },
        "lr_4_vars_lace": {
            "best_params": gs_lr_lace.best_params_,
            "cv_mean": round(float(np.mean(lr_lace_folds)), 4),
            "cv_std": round(float(np.std(lr_lace_folds, ddof=0)), 4),
            "test_auc": round(float(roc_auc_score(y_te, lr_lace_p)), 4),
            "test_ic95": [round(lr_lace_ic[0], 4), round(lr_lace_ic[1], 4)],
            "test_pr_auc": round(float(average_precision_score(y_te, lr_lace_p)), 4),
            "brier_raw": round(float(brier_score_loss(y_te, lr_lace_p)), 4),
            "brier_platt": round(float(brier_score_loss(y_te, lr_lace_platt)), 4),
            "delong_vs_lace": {"diff": round(diff_ll, 4), "p": round(p_ll, 5)},
        },
        "modelos_c4_vs_lace": {},
    }
    for mname in ["Regressão Logística", "Random Forest", "XGBoost"]:
        _, _, diff, p = delong_roc_test(y_te, proba_store["cenario_4"][mname], lace_te)
        _, _, diff4, p4 = delong_roc_test(y_te, proba_store["cenario_4"][mname], lr_lace_p)
        lace_res["modelos_c4_vs_lace"][mname] = {
            "diff_vs_lace": round(diff, 4), "p_vs_lace": round(p, 5),
            "diff_vs_lr4": round(diff4, 4), "p_vs_lr4": round(p4, 5),
        }

    # 5. Sensitivity analyses (with 10-seed leakage using exact Scenario 4 hyperparams!)
    print("Executando análises de sensibilidade...", flush=True)
    seeds = [0, 7, 13, 21, 42, 77, 99, 123, 256, 999]
    def _make_c4_models(rat):
        return {
            "Regressão Logística": LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_split=2, class_weight="balanced", random_state=42, n_jobs=1),
            "XGBoost": xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, eval_metric="logloss", scale_pos_weight=rat, random_state=42, n_jobs=1),
        }

    grouped_10 = {m: [] for m in ["Regressão Logística", "Random Forest", "XGBoost"]}
    leak_10_test = {m: [] for m in ["Regressão Logística", "Random Forest", "XGBoost"]}
    leak_10_train = {m: [] for m in ["Regressão Logística", "Random Forest", "XGBoost"]}
    leak_s42 = {}

    for s in seeds:
        tr_s, te_s = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=s).split(X, y, groups=groups))
        rat_g = float((y.iloc[tr_s] == 0).sum() / (y.iloc[tr_s] == 1).sum())
        for m, clf in _make_c4_models(rat_g).items():
            pipe = Pipeline([("pre", build_preproc(X.iloc[tr_s])), ("clf", clf)]).fit(X.iloc[tr_s], y.iloc[tr_s])
            grouped_10[m].append(roc_auc_score(y.iloc[te_s], pipe.predict_proba(X.iloc[te_s])[:, 1]))

        X_l_tr, X_l_te, y_l_tr, y_l_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=s)
        rat_l = float((y_l_tr == 0).sum() / (y_l_tr == 1).sum())
        for m, clf in _make_c4_models(rat_l).items():
            pipe = Pipeline([("pre", build_preproc(X_l_tr)), ("clf", clf)]).fit(X_l_tr, y_l_tr)
            tr_a = float(roc_auc_score(y_l_tr, pipe.predict_proba(X_l_tr)[:, 1]))
            te_a = float(roc_auc_score(y_l_te, pipe.predict_proba(X_l_te)[:, 1]))
            leak_10_train[m].append(tr_a)
            leak_10_test[m].append(te_a)
            if s == 42:
                leak_s42[m] = {"train_auc": round(tr_a, 4), "test_auc": round(te_a, 4)}

    # Transferred patients analysis
    mask_te_nt = (X_te["tipo_alta_hospitalar"] != "Transferência para outro hospital")
    mask_tr_nt = (X_tr["tipo_alta_hospitalar"] != "Transferência para outro hospital")
    transf_tot = df_est[df_est["tipo_alta_hospitalar"] == "Transferência para outro hospital"]
    transf_te = df_est.iloc[te_idx][df_est.iloc[te_idx]["tipo_alta_hospitalar"] == "Transferência para outro hospital"]

    no_transf_res = {
        "total_transferidos": int(len(transf_tot)),
        "total_transferidos_readm": int(transf_tot["alvo_reinternacao_30_dias"].sum()),
        "teste_transferidos": int(len(transf_te)),
        "teste_transferidos_readm": int(transf_te["alvo_reinternacao_30_dias"].sum()),
        "n_teste_sem_transf": int(mask_te_nt.sum()),
        "readm_teste_sem_transf": int(y_te[mask_te_nt].sum()),
        "modelos": {},
    }
    rat_nt = float((y_tr[mask_tr_nt] == 0).sum() / (y_tr[mask_tr_nt] == 1).sum())
    for mname, est, grid in [
        ("Regressão Logística", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42), lr_grid),
        ("Random Forest", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1), rf_grid),
        ("XGBoost", xgb.XGBClassifier(eval_metric="logloss", scale_pos_weight=rat_nt, random_state=42, n_jobs=1), xgb_grid),
    ]:
        auc_same = float(roc_auc_score(y_te[mask_te_nt], proba_store["cenario_4"][mname][mask_te_nt.values]))
        gs_nt = GridSearchCV(Pipeline([("pre", build_preproc(X_tr[mask_tr_nt])), ("clf", est)]), grid, cv=sgkf, scoring="roc_auc", n_jobs=1)
        gs_nt.fit(X_tr[mask_tr_nt], y_tr[mask_tr_nt], groups=g_tr[mask_tr_nt])
        auc_ret = float(roc_auc_score(y_te[mask_te_nt], gs_nt.best_estimator_.predict_proba(X_te[mask_te_nt])[:, 1]))
        no_transf_res["modelos"][mname] = {"mesmo_teste": round(auc_same, 4), "retreino": round(auc_ret, 4)}

    # No-geography ablation
    X_tr_ng = X_tr.drop(columns=["endereco_bairro", "endereco_cidade"])
    X_te_ng = X_te.drop(columns=["endereco_bairro", "endereco_cidade"])
    no_geo_res = {}
    for mname, est, grid in [
        ("Regressão Logística", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42), lr_grid),
        ("Random Forest", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=1), rf_grid),
        ("XGBoost", xgb.XGBClassifier(eval_metric="logloss", scale_pos_weight=ratio, random_state=42, n_jobs=1), xgb_grid),
    ]:
        gs_ng = GridSearchCV(Pipeline([("pre", build_preproc(X_tr_ng)), ("clf", est)]), grid, cv=sgkf, scoring="roc_auc", n_jobs=1)
        gs_ng.fit(X_tr_ng, y_tr, groups=g_tr)
        auc_ng = float(roc_auc_score(y_te, gs_ng.best_estimator_.predict_proba(X_te_ng)[:, 1]))
        delta = auc_ng - scenarios_res["cenario_4"]["modelos"][mname]["test_auc"]
        no_geo_res[mname] = {"test_auc": round(auc_ng, 4), "delta": round(delta, 4)}

    # Exclusion of Cap II Neoplasias (CV + Test!)
    df_no_onc = df_est[df_est["Cap_II_Neoplasias"] == 0].copy()
    X_no = df_no_onc.drop(columns=["alvo_reinternacao_30_dias", "prontuario"])
    y_no = df_no_onc["alvo_reinternacao_30_dias"]
    g_no = df_no_onc["prontuario"]
    tr_no, te_no = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(X_no, y_no, groups=g_no))
    rat_no = float((y_no.iloc[tr_no] == 0).sum() / (y_no.iloc[tr_no] == 1).sum())
    no_onc_res = {
        "n_total": int(len(df_no_onc)),
        "readm_total": int(y_no.sum()),
        "taxa_total_pct": round(float(y_no.mean() * 100), 2),
        "n_teste": int(len(te_no)),
        "readm_teste": int(y_no.iloc[te_no].sum()),
        "modelos": {},
    }
    for mname, est in _make_c4_models(rat_no).items():
        pipe = Pipeline([("pre", build_preproc(X_no.iloc[tr_no])), ("clf", est)])
        cv_s = cross_val_score(pipe, X_no.iloc[tr_no], y_no.iloc[tr_no], cv=sgkf, groups=g_no.iloc[tr_no], scoring="roc_auc")
        pipe.fit(X_no.iloc[tr_no], y_no.iloc[tr_no])
        te_s = float(roc_auc_score(y_no.iloc[te_no], pipe.predict_proba(X_no.iloc[te_no])[:, 1]))
        no_onc_res["modelos"][mname] = {"cv_mean": round(float(cv_s.mean()), 4), "cv_std": round(float(cv_s.std()), 4), "test_auc": round(te_s, 4)}

    # Subgroups on main test set (exact Scenario 4 probabilities!)
    subgroups_def = {
        "Masculino": X_te["sexo"] == "Masculino",
        "Feminino": X_te["sexo"] == "Feminino",
        "Idade < 60": X_te["idade"] < 60,
        "Idade >= 60": X_te["idade"] >= 60,
        "CIDADE_2": X_te["endereco_cidade"] == "CIDADE_2",
        "Outros municipios": X_te["endereco_cidade"] != "CIDADE_2",
    }
    subgroups_res = {}
    for sname, m in subgroups_def.items():
        subgroups_res[sname] = {
            "n": int(m.sum()),
            "readm_n": int(y_te[m].sum()),
            "readm_pct": round(float(y_te[m].mean() * 100), 1),
            "Regressão Logística": round(float(roc_auc_score(y_te[m], proba_store["cenario_4"]["Regressão Logística"][m.values])), 4),
            "Random Forest": round(float(roc_auc_score(y_te[m], proba_store["cenario_4"]["Random Forest"][m.values])), 4),
            "XGBoost": round(float(roc_auc_score(y_te[m], proba_store["cenario_4"]["XGBoost"][m.values])), 4),
        }

    # 6. SHAP (XGBoost Scenario 4)
    print("Calculando valores SHAP...", flush=True)
    xgb_c4 = est_store["cenario_4"]["XGBoost"]
    pre_fit = xgb_c4.named_steps["pre"]
    clf_fit = xgb_c4.named_steps["clf"]
    X_te_proc = pre_fit.transform(X_te)
    feat_names = [f.replace("num__", "").replace("cat__", "") for f in pre_fit.get_feature_names_out()]
    X_te_df = pd.DataFrame(X_te_proc, columns=feat_names)
    sv = shap.TreeExplainer(clf_fit).shap_values(X_te_df)
    mean_abs = np.abs(sv).mean(axis=0)
    shap_list = []
    for j, fn in enumerate(feat_names):
        vc = X_te_proc[:, j]
        sc = sv[:, j]
        corr = float(np.corrcoef(vc, sc)[0, 1]) if np.std(vc) > 0 else 0.0
        shap_list.append({
            "variavel": fn,
            "mean_abs_shap": round(float(mean_abs[j]), 4),
            "corr": round(corr, 3),
            "shap_min": round(float(sc.min()), 3),
            "shap_max": round(float(sc.max()), 3),
        })
    shap_list.sort(key=lambda d: -d["mean_abs_shap"])

    # 7. Column dictionary stats
    cols_meta = []
    for col in df_est.columns:
        miss = int(df_est[col].isna().sum())
        cols_meta.append({
            "coluna": col,
            "dtype": str(df_est[col].dtype),
            "nunique": int(df_est[col].nunique()),
            "faltantes_n": miss,
            "faltantes_pct": round(miss / len(df_est) * 100, 2),
        })

    output = {
        "versoes": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "shap": shap.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "ratio_desbalanceamento": round(ratio, 4),
        "coorte": cohort_info,
        "cids_charlson": cid_info,
        "baseline_bruto": raw_res,
        "cenarios": scenarios_res,
        "cenario_4_pairwise": c4_pairwise,
        "lace_comparacao": lace_res,
        "sensibilidade": {
            "agrupado_10_sementes": {
                m: {
                    "mean": round(float(np.mean(v)), 4),
                    "std": round(float(np.std(v, ddof=1)), 4),
                    "min": round(float(np.min(v)), 4),
                    "max": round(float(np.max(v)), 4),
                } for m, v in grouped_10.items()
            },
            "vazamento_semente_42": leak_s42,
            "vazamento_10_sementes": {
                m: {
                    "train_mean": round(float(np.mean(leak_10_train[m])), 4),
                    "test_mean": round(float(np.mean(leak_10_test[m])), 4),
                    "test_std": round(float(np.std(leak_10_test[m], ddof=1)), 4),
                    "delta_mean_sobre_agrupado": round(float(np.mean(leak_10_test[m]) - np.mean(grouped_10[m])), 4),
                } for m in grouped_10
            },
            "sem_transferidos": no_transf_res,
            "sem_geografia": no_geo_res,
            "sem_neoplasias": no_onc_res,
            "subgrupos_teste": subgroups_res,
        },
        "shap_top15": shap_list[:15],
        "dicionario_colunas": cols_meta,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"Pipeline concluído! JSON salvo em {OUT_JSON}", flush=True)

    # 8. Exportar CSVs unificados para tabelas e figuras
    csv_dir = os.path.join(os.path.dirname(__file__), "csv")
    os.makedirs(csv_dir, exist_ok=True)

    # 8.1 coorte_perfil.csv
    coorte_rows = []
    for particao in ["total", "treino", "teste"]:
        row = {"particao": particao}
        row.update(cohort_info[particao])
        coorte_rows.append(row)
    pd.DataFrame(coorte_rows).to_csv(os.path.join(csv_dir, "coorte_perfil.csv"), index=False, encoding="utf-8")

    # 8.2 qualidade_cids.csv
    cid_rows = []
    for d_c in cid_info["campos"]:
        cid_rows.append(dict(d_c))
    cid_rows.append({
        "campo": "Total da Coorte",
        "preenchidos": "", "preenchidos_pct": "", "vazios": "", "vazios_pct": "",
        "total_cids": cid_info["total_cids"],
        "cids_4dig": cid_info["total_4dig"],
        "cids_4dig_pct": cid_info["total_4dig_pct"],
        "cids_3dig": cid_info["total_3dig"],
        "cids_3dig_pct": cid_info["total_3dig_pct"],
    })
    pd.DataFrame(cid_rows).to_csv(os.path.join(csv_dir, "qualidade_cids.csv"), index=False, encoding="utf-8")

    # 8.3 cenarios_resultados.csv
    cen_rows = []
    for skey in ["cenario_1", "cenario_2", "cenario_3", "cenario_4"]:
        sc = scenarios_res[skey]
        for mname in ["Regressão Logística", "Random Forest", "XGBoost"]:
            d_m = sc["modelos"][mname]
            dl = d_m.get("delong_vs_c1", {})
            cen_rows.append({
                "cenario_key": skey,
                "cenario_nome": sc["nome"],
                "p": sc["p"],
                "algoritmo": mname,
                "cv_mean": d_m["cv_mean"],
                "cv_std": d_m["cv_std"],
                "test_auc": d_m["test_auc"],
                "ic95_lo": d_m["test_ic95"][0],
                "ic95_hi": d_m["test_ic95"][1],
                "test_pr_auc": d_m["test_pr_auc"],
                "t_star": d_m["t_star"],
                "sensibilidade_t_star_pct": d_m["sensibilidade_t_star_pct"],
                "brier_raw": d_m["brier_raw"],
                "brier_platt": d_m["brier_platt"],
                "delong_diff_c1": dl.get("diff", ""),
                "delong_p_c1": dl.get("p", ""),
            })
    pd.DataFrame(cen_rows).to_csv(os.path.join(csv_dir, "cenarios_resultados.csv"), index=False, encoding="utf-8")

    # 8.4 desempenho_cenario4_e_lace.csv
    la = lace_res["lace_aproximado"]
    lr4 = lace_res["lr_4_vars_lace"]
    des_rows = [
        {
            "modelo_id": "lace_aproximado",
            "modelo_label": "\\textit{LACE} (aproximado)",
            "cv_mean": "", "cv_std": "",
            "test_auc": la["test_auc"], "ic95_lo": la["test_ic95"][0], "ic95_hi": la["test_ic95"][1],
            "test_pr_auc": la["test_pr_auc"],
            "brier_raw": "", "brier_platt": "",
            "delong_diff_lace": "", "delong_p_lace": "",
            "delong_diff_lr4": "", "delong_p_lr4": "",
        },
        {
            "modelo_id": "lr_4_vars_lace",
            "modelo_label": "Regressão Logística (4 vars. \\textit{LACE})",
            "cv_mean": lr4["cv_mean"], "cv_std": lr4["cv_std"],
            "test_auc": lr4["test_auc"], "ic95_lo": lr4["test_ic95"][0], "ic95_hi": lr4["test_ic95"][1],
            "test_pr_auc": lr4["test_pr_auc"],
            "brier_raw": lr4["brier_raw"], "brier_platt": lr4["brier_platt"],
            "delong_diff_lace": lr4["delong_vs_lace"]["diff"], "delong_p_lace": lr4["delong_vs_lace"]["p"],
            "delong_diff_lr4": "", "delong_p_lr4": "",
        },
    ]
    label_map = {
        "Regressão Logística": ("rl_c4", "Regressão Logística ($C=0,01$)"),
        "Random Forest": ("rf_c4", "Random Forest (Apêndice~\\ref{ap:hiperparametros})"),
        "XGBoost": ("xgb_c4", "XGBoost (Apêndice~\\ref{ap:hiperparametros})"),
    }
    for mname in ["Regressão Logística", "Random Forest", "XGBoost"]:
        d_m = scenarios_res["cenario_4"]["modelos"][mname]
        cmp = lace_res["modelos_c4_vs_lace"][mname]
        mid, mlabel = label_map[mname]
        des_rows.append({
            "modelo_id": mid,
            "modelo_label": mlabel,
            "cv_mean": d_m["cv_mean"], "cv_std": d_m["cv_std"],
            "test_auc": d_m["test_auc"], "ic95_lo": d_m["test_ic95"][0], "ic95_hi": d_m["test_ic95"][1],
            "test_pr_auc": d_m["test_pr_auc"],
            "brier_raw": d_m["brier_raw"], "brier_platt": d_m["brier_platt"],
            "delong_diff_lace": cmp["diff_vs_lace"], "delong_p_lace": cmp["p_vs_lace"],
            "delong_diff_lr4": cmp["diff_vs_lr4"], "delong_p_lr4": cmp["p_vs_lr4"],
        })
    pd.DataFrame(des_rows).to_csv(os.path.join(csv_dir, "desempenho_cenario4_e_lace.csv"), index=False, encoding="utf-8")

    # 8.5 sensibilidade_resultados.csv
    sens = output["sensibilidade"]
    sens_rows = []
    for mname in ["Regressão Logística", "Random Forest", "XGBoost"]:
        pass
    sens_rows.append({
        "experimento_id": "baseline_bruto",
        "rl_v1": raw_res["Regressão Logística"]["test_auc"], "rl_v2": raw_res["Regressão Logística"]["train_auc"],
        "rf_v1": raw_res["Random Forest"]["test_auc"], "rf_v2": raw_res["Random Forest"]["train_auc"],
        "xgb_v1": raw_res["XGBoost"]["test_auc"], "xgb_v2": raw_res["XGBoost"]["train_auc"],
        "meta_n": raw_res["n_colunas_ohe"], "meta_aux": int(len(y_te)),
    })
    ag10 = sens["agrupado_10_sementes"]
    sens_rows.append({
        "experimento_id": "agrupado_10_sementes",
        "rl_v1": ag10["Regressão Logística"]["mean"], "rl_v2": ag10["Regressão Logística"]["std"],
        "rf_v1": ag10["Random Forest"]["mean"], "rf_v2": ag10["Random Forest"]["std"],
        "xgb_v1": ag10["XGBoost"]["mean"], "xgb_v2": ag10["XGBoost"]["std"],
        "meta_n": 10, "meta_aux": "",
    })
    vz10 = sens["vazamento_10_sementes"]
    sens_rows.append({
        "experimento_id": "vazamento_10_sementes",
        "rl_v1": vz10["Regressão Logística"]["test_mean"], "rl_v2": vz10["Regressão Logística"]["delta_mean_sobre_agrupado"],
        "rf_v1": vz10["Random Forest"]["test_mean"], "rf_v2": vz10["Random Forest"]["delta_mean_sobre_agrupado"],
        "xgb_v1": vz10["XGBoost"]["test_mean"], "xgb_v2": vz10["XGBoost"]["delta_mean_sobre_agrupado"],
        "meta_n": int(len(df_est)), "meta_aux": "",
    })
    st_m = no_transf_res["modelos"]
    sens_rows.append({
        "experimento_id": "sem_transferidos",
        "rl_v1": st_m["Regressão Logística"]["mesmo_teste"], "rl_v2": st_m["Regressão Logística"]["retreino"],
        "rf_v1": st_m["Random Forest"]["mesmo_teste"], "rf_v2": st_m["Random Forest"]["retreino"],
        "xgb_v1": st_m["XGBoost"]["mesmo_teste"], "xgb_v2": st_m["XGBoost"]["retreino"],
        "meta_n": no_transf_res["n_teste_sem_transf"], "meta_aux": no_transf_res["readm_teste_sem_transf"],
    })
    sens_rows.append({
        "experimento_id": "sem_geografia",
        "rl_v1": no_geo_res["Regressão Logística"]["test_auc"], "rl_v2": no_geo_res["Regressão Logística"]["delta"],
        "rf_v1": no_geo_res["Random Forest"]["test_auc"], "rf_v2": no_geo_res["Random Forest"]["delta"],
        "xgb_v1": no_geo_res["XGBoost"]["test_auc"], "xgb_v2": no_geo_res["XGBoost"]["delta"],
        "meta_n": int(len(y_te)), "meta_aux": "",
    })
    on_m = no_onc_res["modelos"]
    sens_rows.append({
        "experimento_id": "sem_neoplasias",
        "rl_v1": on_m["Regressão Logística"]["cv_mean"], "rl_v2": on_m["Regressão Logística"]["test_auc"],
        "rf_v1": on_m["Random Forest"]["cv_mean"], "rf_v2": on_m["Random Forest"]["test_auc"],
        "xgb_v1": on_m["XGBoost"]["cv_mean"], "xgb_v2": on_m["XGBoost"]["test_auc"],
        "meta_n": no_onc_res["n_total"], "meta_aux": f"{no_onc_res['readm_total']}|{no_onc_res['taxa_total_pct']}",
    })
    pd.DataFrame(sens_rows).to_csv(os.path.join(csv_dir, "sensibilidade_resultados.csv"), index=False, encoding="utf-8")

    # 8.6 shap_top15_ranking.csv & shap_valores_teste_top15.csv & shap_features_teste_top15.csv
    top15 = shap_list[:15]
    pd.DataFrame([{"posicao": i + 1, **d_s} for i, d_s in enumerate(top15)]).to_csv(
        os.path.join(csv_dir, "shap_top15_ranking.csv"), index=False, encoding="utf-8"
    )
    top15_names = [d_s["variavel"] for d_s in top15]
    top15_idx = [feat_names.index(nm) for nm in top15_names]
    pd.DataFrame(sv[:, top15_idx], columns=top15_names).to_csv(
        os.path.join(csv_dir, "shap_valores_teste_top15.csv"), index=False, encoding="utf-8"
    )
    X_te_df[top15_names].to_csv(
        os.path.join(csv_dir, "shap_features_teste_top15.csv"), index=False, encoding="utf-8"
    )

    # 8.7 dicionario_variaveis.csv
    pd.DataFrame(cols_meta).to_csv(os.path.join(csv_dir, "dicionario_variaveis.csv"), index=False, encoding="utf-8")

    # 8.8 teste_predicoes_cenario4.csv (curvas ROC / PR / calibração)
    pd.DataFrame({
        "y_true": y_te.values.astype(int),
        "prob_raw_rl": proba_store["cenario_4"]["Regressão Logística"],
        "prob_raw_rf": proba_store["cenario_4"]["Random Forest"],
        "prob_raw_xgb": proba_store["cenario_4"]["XGBoost"],
        "prob_platt_rl": platt_store["cenario_4"]["Regressão Logística"],
        "prob_platt_rf": platt_store["cenario_4"]["Random Forest"],
        "prob_platt_xgb": platt_store["cenario_4"]["XGBoost"],
        "lace_score": lace_te,
        "prob_raw_lr_lace": lr_lace_p,
        "prob_platt_lr_lace": lr_lace_platt,
    }).to_csv(os.path.join(csv_dir, "teste_predicoes_cenario4.csv"), index=False, encoding="utf-8")

    # 8.9 calibracao_bins_cenario4.csv
    calib_rows = []
    for mname in ["Regressão Logística", "Random Forest", "XGBoost"]:
        dm = scenarios_res["cenario_4"]["modelos"][mname]
        for tipo, key in [("raw", "calib_raw_bins"), ("platt", "calib_platt_bins")]:
            for idx_b, (pm, fo) in enumerate(dm[key], start=1):
                calib_rows.append({
                    "tipo": tipo, "modelo": mname, "bin_idx": idx_b,
                    "prob_media_predita": pm, "fracao_observada": fo,
                })
    pd.DataFrame(calib_rows).to_csv(os.path.join(csv_dir, "calibracao_bins_cenario4.csv"), index=False, encoding="utf-8")

    print(f"CSVs exportados com sucesso em {csv_dir}", flush=True)


if __name__ == "__main__":
    main()
