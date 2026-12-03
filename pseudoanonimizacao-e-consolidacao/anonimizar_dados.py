import pandas as pd
import hashlib
import os
import warnings

# Suprimir avisos do pandas para manter o terminal limpo
warnings.filterwarnings('ignore')

# Definição dos Caminhos 
INPUT_PATH = r"C:\Users\kerwa\Documents\HE-UFPel\TCC\dados\dataset_consolidado_tcc_limpo.csv"
OUTPUT_DIR = r"C:\Users\kerwa\Documents\HE-UFPel\TCC\dataset_anonimizado"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "dataset_anonimizado.csv")

def aplicar_hash(valor):
    """Função para pseudonimizar identificadores únicos usando hash SHA-256."""
    if pd.isna(valor):
        return valor
    return hashlib.sha256(str(valor).encode('utf-8')).hexdigest()[:16]

def anonimizar_geografia(df, coluna, prefixo, limite_k=5):
    """Aplica K-anonimato e mascaramento para dados geográficos."""
    if coluna not in df.columns:
        return df
    
    # Tratar valores nulos
    df[coluna] = df[coluna].fillna('DESCONHECIDO').astype(str).str.strip().str.upper()
    
    # 1. K-anonimato: Locais com menos pacientes que o limite viram 'OUTROS'
    frequencias = df[coluna].value_counts()
    locais_frequentes = frequencias[frequencias >= limite_k].index
    df[coluna] = df[coluna].apply(lambda x: x if x in locais_frequentes else 'OUTROS')
    
    # 2. Mascaramento: Substituir nomes reais por categorias genéricas (Ex: Bairro_1)
    locais_unicos = [loc for loc in df[coluna].unique() if loc not in ['OUTROS', 'DESCONHECIDO']]
    
    # Criar o dicionário de mapeamento
    mapa_locais = {loc: f"{prefixo}_{i+1}" for i, loc in enumerate(locais_unicos)}
    mapa_locais['OUTROS'] = f"{prefixo}_OUTROS"
    mapa_locais['DESCONHECIDO'] = f"{prefixo}_DESCONHECIDO"
    
    # Aplicar o mapeamento
    df[coluna] = df[coluna].map(mapa_locais)
    
    return df

def main():
    print("Iniciando a leitura do dataset...")
    df = pd.read_csv(INPUT_PATH, sep=';', encoding='utf-8')

    print("Aplicando Supressão (remoção de identificadores diretos e sem variância)...")
    # Removendo nome e a UF (pois a variância de UF é quase nula e não ajuda o modelo)
    colunas_remover = ['nome', 'endereco_uf']
    df = df.drop(columns=[col for col in colunas_remover if col in df.columns], errors='ignore')

    print("Aplicando Pseudonimização (mascaramento de prontuários e códigos únicos)...")
    colunas_pseudo = ['prontuario', 'codigo_internacao', 'codigo_reinternacao_30_dias']
    for col in colunas_pseudo:
        if col in df.columns:
            df[col] = df[col].apply(aplicar_hash)

    print("Aplicando Anonimização Geográfica Segura (K-anonimato em Bairros e Cidades)...")
    # Mantém o padrão analítico, mas esconde os nomes reais. 
    # O limite_k=5 garante que bairros com menos de 5 pessoas sejam agrupados como "OUTROS".
    df = anonimizar_geografia(df, 'endereco_cidade', prefixo='CIDADE', limite_k=5)
    df = anonimizar_geografia(df, 'endereco_bairro', prefixo='BAIRRO', limite_k=5)

    print("Aplicando Generalização (cálculo de idade e agrupamento de datas)...")
    colunas_datas = ['data_nascimento', 'data_admissao', 'data_alta', 'data_reinternacao_30_dias']
    for col in colunas_datas:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce', dayfirst=True)

    # Criar coluna 'idade' com base na data de admissão e remover 'data_nascimento'
    if 'data_nascimento' in df.columns and 'data_admissao' in df.columns:
        df['idade'] = (df['data_admissao'] - df['data_nascimento']).dt.days // 365
        df = df.drop(columns=['data_nascimento'])

    # Generalizar as datas restantes para Mês/Ano
    for col in ['data_admissao', 'data_alta', 'data_reinternacao_30_dias']:
        if col in df.columns:
            df[col] = df[col].dt.to_period('M')

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Salvando dataset anonimizado...")
    df.to_csv(OUTPUT_FILE, sep=';', index=False, encoding='utf-8-sig')
    
    print("-" * 50)
    print(f"Dataset anonimizado salvo em:\n{OUTPUT_FILE}")

if __name__ == "__main__":
    main()