import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
os.environ['MPLCONFIGDIR'] = os.path.abspath('./.mpl_config')

import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Modelagem e Validação
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, f1_score, recall_score,
    precision_score, average_precision_score, brier_score_loss
)

import xgboost as xgb
import shap

warnings.filterwarnings('ignore')

# ==============================================================================
# TREINAMENTO, OTIMIZAÇÃO E AVALIAÇÃO DOS MODELOS DE ML
# ==============================================================================
# Entrada: dataset_estruturado_tcc.csv (gerado pelo preparar_dataset.py)
# Saídas:  Logs estatísticos, Métricas de Teste com IC 95% e Gráfico SHAP
# ==============================================================================

def calcular_ic_auc_bootstrap(y_true, y_proba, n_bootstraps=1000, random_state=42):
    """Calcula o Intervalo de Confiança de 95% do ROC-AUC por Bootstrap no teste."""
    rng = np.random.RandomState(random_state)
    bootstrapped_scores = []
    y_true_arr = np.array(y_true)
    y_proba_arr = np.array(y_proba)
    n = len(y_true_arr)

    for _ in range(n_bootstraps):
        indices = rng.randint(0, n, n)
        if len(np.unique(y_true_arr[indices])) < 2:
            continue
        score = roc_auc_score(y_true_arr[indices], y_proba_arr[indices])
        bootstrapped_scores.append(score)

    sorted_scores = np.sort(bootstrapped_scores)
    ic_inferior = float(np.percentile(sorted_scores, 2.5))
    ic_superior = float(np.percentile(sorted_scores, 97.5))
    return ic_inferior, ic_superior

def selecionar_limiar_clinico_no_treino(y_train, y_train_proba_cv, recall_alvo=0.60):
    """
    Encontra o limiar de decisão clínico estritamente no treino usando as probabilidades
    fora de dobra (cross_val_predict), visando sensibilidade mínima (>= 60%).
    """
    limiares = np.linspace(0.05, 0.95, 181)
    melhor_limiar_f1 = 0.50
    melhor_f1 = -1.0
    limiar_clinico = None
    melhor_f1_clinico = -1.0

    for t in limiares:
        preds = (y_train_proba_cv >= t).astype(int)
        rec = recall_score(y_train, preds, zero_division=0)
        f1 = f1_score(y_train, preds, zero_division=0)

        if f1 > melhor_f1:
            melhor_f1 = f1
            melhor_limiar_f1 = t

        if rec >= recall_alvo:
            if f1 > melhor_f1_clinico:
                melhor_f1_clinico = f1
                limiar_clinico = t

    if limiar_clinico is None:
        limiar_clinico = melhor_limiar_f1

    return float(limiar_clinico)

def main():
    print("=" * 80, flush=True)
    print("TREINAMENTO E VALIDAÇÃO DE MODELOS DE READMISSÃO", flush=True)
    print("=" * 80, flush=True)

    caminho_dados = 'dataset_estruturado_tcc.csv'
    if not os.path.exists(caminho_dados):
        caminho_dados = r"C:\Users\kerwa\Documents\HE-UFPel\TCC\dados\dataset_estruturado_tcc.csv"

    print(f"Carregando dataset estruturado: {caminho_dados}...", flush=True)
    df = pd.read_csv(caminho_dados, sep=';', encoding='utf-8')
    print(f"   -> Total de internações: {len(df)} | Pacientes únicos: {df['prontuario'].nunique()}", flush=True)

    # Separação entre Variáveis Independentes (X), Alvo (y) e Grupos (prontuario)
    X = df.drop(columns=['alvo_reinternacao_30_dias'])
    y = df['alvo_reinternacao_30_dias']
    groups = X['prontuario']
    X = X.drop(columns=['prontuario'])

    # Divisão Agrupada Treino/Teste (80/20 por Paciente)
    print("\n2. Divisão Agrupada 80/20 por Prontuário (Prevenção de Data Leakage)...", flush=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
    groups_train = groups.iloc[train_idx]
    groups_test = groups.iloc[test_idx]

    print(f"   Treino: {len(X_train)} internações ({groups_train.nunique()} pacientes)", flush=True)
    print(f"   Teste:  {len(X_test)} internações ({groups_test.nunique()} pacientes)", flush=True)

    # Pipelines de Pré-processamento (Ajustados apenas no Treino)
    colunas_numericas = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    colunas_categoricas = X.select_dtypes(include=['object', 'category']).columns.tolist()

    pipeline_num = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    pipeline_cat = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', pipeline_num, colunas_numericas),
        ('cat', pipeline_cat, colunas_categoricas)
    ])

    # Otimização dos Modelos com StratifiedGroupKFold
    print("\n3. Treinamento e Otimização com StratifiedGroupKFold...", flush=True)
    sgkf = StratifiedGroupKFold(n_splits=5)
    ratio_desbalanceamento = (y_train == 0).sum() / (y_train == 1).sum()

    melhores_modelos = {}
    cv_scores = {}

    # --- BASELINE: REGRESSÃO LOGÍSTICA ---
    print("   -> Baseline (Regressão Logística)...", flush=True)
    lr_pipe = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
    ])
    lr_grid = GridSearchCV(lr_pipe, {'classifier__C': [0.01, 0.1, 1.0, 10.0]}, cv=sgkf, scoring='roc_auc', n_jobs=1)
    lr_grid.fit(X_train, y_train, groups=groups_train)
    melhores_modelos['Logistic Regression'] = lr_grid.best_estimator_
    cv_scores['Logistic Regression'] = lr_grid.best_score_
    print(f"      Melhores parâmetros: {lr_grid.best_params_} | AUC-ROC CV: {lr_grid.best_score_:.4f}", flush=True)

    # --- RANDOM FOREST ---
    print("   -> Random Forest...", flush=True)
    rf_pipe = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=1))
    ])
    rf_params = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [5, 10, None],
        'classifier__min_samples_split': [2, 5]
    }
    rf_grid = GridSearchCV(rf_pipe, rf_params, cv=sgkf, scoring='roc_auc', n_jobs=1)
    rf_grid.fit(X_train, y_train, groups=groups_train)
    melhores_modelos['Random Forest'] = rf_grid.best_estimator_
    cv_scores['Random Forest'] = rf_grid.best_score_
    print(f"      Melhores parâmetros: {rf_grid.best_params_} | AUC-ROC CV: {rf_grid.best_score_:.4f}", flush=True)

    # --- XGBOOST ---
    print("   -> XGBoost...", flush=True)
    xgb_pipe = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(
            eval_metric='logloss',
            scale_pos_weight=ratio_desbalanceamento,
            random_state=42,
            n_jobs=1
        ))
    ])
    xgb_params = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [3, 5],
        'classifier__learning_rate': [0.05, 0.1]
    }
    xgb_grid = GridSearchCV(xgb_pipe, xgb_params, cv=sgkf, scoring='roc_auc', n_jobs=1)
    xgb_grid.fit(X_train, y_train, groups=groups_train)
    melhores_modelos['XGBoost'] = xgb_grid.best_estimator_
    cv_scores['XGBoost'] = xgb_grid.best_score_
    print(f"      Melhores parâmetros: {xgb_grid.best_params_} | AUC-ROC CV: {xgb_grid.best_score_:.4f}", flush=True)

    # Avaliação de Desempenho no Teste com Limiar Definido no Treino
    print("\n" + "=" * 80, flush=True)
    print("4. AVALIAÇÃO DE DESEMPENHO NO TESTE COM LIMIAR CLÍNICO DO TREINO", flush=True)
    print("=" * 80, flush=True)

    vencedor_cv = max(cv_scores.keys(), key=lambda k: cv_scores[k])
    print(f"-> Vencedor Selecionado pela Validação Cruzada (best_score_): {vencedor_cv} (AUC-CV = {cv_scores[vencedor_cv]:.4f})\n", flush=True)

    logs_resultado = {}

    for nome, modelo in melhores_modelos.items():
        # Probabilidades fora de dobra no treino
        y_train_proba_cv = cross_val_predict(
            modelo, X_train, y_train, cv=sgkf, groups=groups_train, method='predict_proba', n_jobs=1
        )[:, 1]

        # Limiar clínico estabelecido estritamente no treino
        limiar_clinico = selecionar_limiar_clinico_no_treino(y_train, y_train_proba_cv, recall_alvo=0.60)

        # Avaliação no teste
        y_test_proba = modelo.predict_proba(X_test)[:, 1]
        y_test_pred = (y_test_proba >= limiar_clinico).astype(int)

        auc = roc_auc_score(y_test, y_test_proba)
        pr_auc = average_precision_score(y_test, y_test_proba)
        ic_inf, ic_sup = calcular_ic_auc_bootstrap(y_test, y_test_proba)

        rec = recall_score(y_test, y_test_pred)
        prec = precision_score(y_test, y_test_pred)
        f1 = f1_score(y_test, y_test_pred)
        cm = confusion_matrix(y_test, y_test_pred)

        print(f"--- Resultados: {nome} ---", flush=True)
        print(f"   AUC-ROC Teste:          {auc:.4f} (IC 95%: [{ic_inf:.4f} - {ic_sup:.4f}])", flush=True)
        print(f"   PR-AUC (Avg Precision): {pr_auc:.4f}", flush=True)
        print(f"   Limiar Clínico Treino:  {limiar_clinico:.2f}", flush=True)
        print(f"   Sensibilidade (Recall): {rec:.4f}", flush=True)
        print(f"   Precisão:               {prec:.4f}", flush=True)
        print(f"   F1-Score:               {f1:.4f}", flush=True)
        print("   Matriz de Confusão:")
        print(cm, "\n", flush=True)

        logs_resultado[nome] = {
            'cv_auc_best_score': round(float(cv_scores[nome]), 4),
            'test_auc': round(float(auc), 4),
            'test_auc_ic95': [round(ic_inf, 4), round(ic_sup, 4)],
            'test_pr_auc': round(float(pr_auc), 4),
            'limiar_clinico_treino': round(limiar_clinico, 2),
            'recall': round(float(rec), 4),
            'precision': round(float(prec), 4),
            'f1_score': round(float(f1), 4),
            'matriz_confusao': cm.tolist()
        }

    with open('resultado_experimento.json', 'w', encoding='utf-8') as f:
        json.dump(logs_resultado, f, indent=4, ensure_ascii=False)
    print("Resultados salvos com sucesso em 'resultado_experimento.json'.", flush=True)

    #Explicabilidade Clínica com SHAP
    print("\n5. Gerando Explicabilidade Clínica (SHAP)...", flush=True)
    modelo_venc = melhores_modelos[vencedor_cv]
    preproc_fit = modelo_venc.named_steps['preprocessor']
    clf_fit = modelo_venc.named_steps['classifier']

    X_test_proc = preproc_fit.transform(X_test)
    feat_names = [f.replace('num__', '').replace('cat__', '').replace('_', ' ') for f in preproc_fit.get_feature_names_out()]
    X_test_df = pd.DataFrame(X_test_proc, columns=feat_names)

    if isinstance(clf_fit, (RandomForestClassifier, xgb.XGBClassifier)):
        explainer = shap.TreeExplainer(clf_fit)
        shap_values = explainer.shap_values(X_test_df)
        shap_plot = shap_values[1] if isinstance(shap_values, list) else (shap_values[:, :, 1] if len(shap_values.shape) == 3 else shap_values)

        plt.figure(figsize=(10, 8))
        plt.title(f"Impacto Clínico das Variáveis - SHAP ({vencedor_cv})", fontsize=12, fontweight='bold', pad=15)
        shap.summary_plot(shap_plot, X_test_df, max_display=15, show=False)
        plt.tight_layout()
        plt.savefig("shap_summary_plot.png")
        print("Gráfico do SHAP salvo em 'shap_summary_plot.png'.", flush=True)
        plt.close()

    print("\n" + "=" * 80, flush=True)
    print("PROCESSO CONCLUÍDO COM SUCESSO!", flush=True)
    print("=" * 80, flush=True)

if __name__ == '__main__':
    main()
