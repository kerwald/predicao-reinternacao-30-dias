import pandas as pd
import numpy as np
import os

# ==============================================================================
# CONFIGURAÇÃO DE DIRETÓRIOS E CAMINHOS
# ==============================================================================
caminho_projeto = r"C:\Users\kerwa\Documents\HE-UFPel\TCC"
caminho_dados = os.path.join(caminho_projeto, "dados")

# ==============================================================================
# Definir a Tabela Base (Tabela 1 - Internações)
# ==============================================================================
print("Carregando e limpando Tabela 1: Internações...")
df_internacoes = pd.read_csv(os.path.join(caminho_dados, 'internacoes_cm_rues_cpa.csv'), sep=';', encoding='utf-16')

# Limpando caracteres invisíveis e aspas dos nomes das colunas
df_internacoes.columns = df_internacoes.columns.str.replace('"', '').str.strip()

# Padronizando as chaves como string para evitar desencontros nos JOINs
df_internacoes['codigo_internacao'] = df_internacoes['codigo_internacao'].astype(str)
df_internacoes['prontuario'] = df_internacoes['prontuario'].astype(str)

# REMOÇÃO DE ÓBITOS E EVASÕES (Tratamento de Vieses / Competing Risks)
df_internacoes['tipo_alta_hospitalar_clean'] = df_internacoes['tipo_alta_hospitalar'].fillna('').astype(str).str.lower()
filtro_obito_evasao = df_internacoes['tipo_alta_hospitalar_clean'].str.contains('obito|óbito|evasao|evasão', na=False)
df_internacoes = df_internacoes[~filtro_obito_evasao].copy()
df_internacoes.drop(columns=['tipo_alta_hospitalar_clean'], inplace=True)
print(f"-> Total de internações após remover óbitos/evasões: {len(df_internacoes)}")

# Criação da Variável Alvo (Target - Y)
df_internacoes['alvo_reinternacao_30_dias'] = np.where(
    df_internacoes['codigo_reinternacao_30_dias'].notna() | df_internacoes['data_reinternacao_30_dias'].notna(), 
    1, 
    0
)

# FORMATO DE DATAS (dd/mm/aaaa)
df_internacoes['data_admissao'] = pd.to_datetime(df_internacoes['data_admissao'], format='%d/%m/%Y', errors='coerce')
df_internacoes['data_alta'] = pd.to_datetime(df_internacoes['data_alta'], format='%d/%m/%Y', errors='coerce')


# ==============================================================================
# Agregar e Juntar a Tabela 2 (Resultados/Evolução Clínica)
# ==============================================================================
print("Carregando Tabela 2: Precaução (Resultados)...")
df_precaucao = pd.read_csv(os.path.join(caminho_dados, 'precaucao.csv'), sep=';', encoding='utf-16')
df_precaucao.columns = df_precaucao.columns.str.replace('"', '').str.strip()

# Padronizando chaves
df_precaucao['nro_internacao'] = df_precaucao['nro_internacao'].astype(str)
df_precaucao['nro_prontuario'] = df_precaucao['nro_prontuario'].astype(str)

# FEATURE ENGINEERING COM INTEIROS
df_precaucao['resultado_atual'] = pd.to_numeric(df_precaucao['resultado_atual'], errors='coerce')

# Assumindo que 3 e 4 representam graus de alerta ou crítico
df_precaucao['flag_critico'] = np.where(df_precaucao['resultado_atual'] >= 3, 1, 0)

# Agrupando por internação e prontuário
df2_agregado = df_precaucao.groupby(['nro_internacao', 'nro_prontuario']).agg(
    contagem_exames=('id', 'count'),                             
    houve_resultado_critico=('flag_critico', 'max'),             
    contagem_atualizacoes=('usuario_update', lambda x: x.notna().sum()) 
).reset_index()

# LEFT JOIN Tabela 1 + Tabela 2
df_master = pd.merge(
    df_internacoes,
    df2_agregado,
    left_on=['codigo_internacao', 'prontuario'],
    right_on=['nro_internacao', 'nro_prontuario'],
    how='left'
)

# Preenche vazios com 0
cols_tabela2 = ['contagem_exames', 'houve_resultado_critico', 'contagem_atualizacoes']
df_master[cols_tabela2] = df_master[cols_tabela2].fillna(0)


# ==============================================================================
# Agregar e Juntar a Tabela 3 (Cirurgias/Procedimentos)
# ==============================================================================
print("Carregando Tabela 3: Cirurgias...")
df_cirurgias = pd.read_csv(os.path.join(caminho_dados, 'cirurgias.csv'), sep=';', encoding='utf-16')
df_cirurgias.columns = df_cirurgias.columns.str.replace('"', '').str.strip()

# Padronizando chave
df_cirurgias['prontuario'] = df_cirurgias['prontuario'].astype(str)

# FORMATO DE DATAS (dd/mm/aaaa)
df_cirurgias['data_agendada_inicio'] = pd.to_datetime(df_cirurgias['data_agendada_inicio'], format='%d/%m/%Y', errors='coerce')

# LIMPEZA DE TEXTO NOS PROCEDIMENTOS
df_cirurgias['proced_sus'] = df_cirurgias['proced_sus'].astype(str)
df_cirurgias['proced_sus'] = df_cirurgias['proced_sus'].str.replace('\n', ' ').str.replace('\r', '').str.strip()
df_cirurgias['proced_sus'] = df_cirurgias['proced_sus'].str.replace(' +', ' ', regex=True) 

# Cruzamento temporal
df3_cruzamento = pd.merge(
    df_cirurgias,
    df_internacoes[['codigo_internacao', 'prontuario', 'data_admissao', 'data_alta']],
    on='prontuario',
    how='inner'
)

# Filtro Temporal: Cirurgia entre admissão e alta
filtro_temporal = (df3_cruzamento['data_agendada_inicio'] >= df3_cruzamento['data_admissao']) & \
                  (df3_cruzamento['data_agendada_inicio'] <= df3_cruzamento['data_alta'])

df3_filtrado = df3_cruzamento[filtro_temporal]

# Agrupando por internação validada temporalmente
df3_agregado = df3_filtrado.groupby(['codigo_internacao', 'prontuario']).agg(
    contagem_procedimentos_cirurgicos=('cod_cirurgia', 'count'),
    descricao_procedimentos=('proced_sus', lambda x: ' | '.join(x.dropna()))
).reset_index()

df3_agregado['teve_cirurgia_nesta_internacao'] = 1

# LEFT JOIN Tabela Master + Tabela 3
print("Gerando a tabela final consolidada...")
df_master = pd.merge(
    df_master,
    df3_agregado,
    on=['codigo_internacao', 'prontuario'],
    how='left'
)

# Limpeza final
df_master['teve_cirurgia_nesta_internacao'] = df_master['teve_cirurgia_nesta_internacao'].fillna(0).astype(int)
df_master['contagem_procedimentos_cirurgicos'] = df_master['contagem_procedimentos_cirurgicos'].fillna(0).astype(int)
df_master['descricao_procedimentos'] = df_master['descricao_procedimentos'].fillna('Nenhum procedimento registrado')

# ==============================================================================
# FINALIZAÇÃO
# ==============================================================================
colunas_para_remover = ['nro_internacao', 'nro_prontuario']
df_master.drop(columns=[col for col in colunas_para_remover if col in df_master.columns], inplace=True)

caminho_saida = os.path.join(caminho_dados, 'dataset_consolidado_tcc_limpo.csv')
# Usamos utf-8-sig na saída para que ele abra perfeitamente no Excel depois
df_master.to_csv(caminho_saida, sep=';', index=False, encoding='utf-8-sig')
print(f"Dataset final salvo em: {caminho_saida}")