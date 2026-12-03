import os
import re
import pandas as pd
import numpy as np

# ==============================================================================
# ENGENHARIA DE ATRIBUTOS E PREPARAÇÃO DO DATASET ESTRUTURADO
# ==============================================================================
# Entrada: dataset_anonimizado.csv (base bruta consolidada)
# Saída:   dataset_estruturado_tcc.csv (base limpa, com CIDs agrupados e sem p >> n)
# ==============================================================================

def extrair_cids(row, colunas_cid):
    """Extrai códigos CID-10 mantendo o 4º caractere quando disponível.
    Normaliza removendo pontos (ex: E11.2 -> E112, K70.3 -> K703, C34 -> C34).
    """
    cids = set()
    for col in colunas_cid:
        val = str(row[col]) if pd.notna(row[col]) else ''
        encontrados = re.findall(r'[A-Za-z]\d{2}(?:\.?\d)?', val)
        for c in encontrados:
            cids.add(c.upper().replace('.', ''))
    return list(cids)

def mapear_capitulo_cid10(cid):
    """Mapeia um código CID-10 de 3 caracteres para o seu respectivo Capítulo da OMS."""
    letra = cid[0]
    num = int(cid[1:3])
    if letra in ['A', 'B']: return 'Cap_I_Infecciosas'
    elif letra == 'C' or (letra == 'D' and num <= 48): return 'Cap_II_Neoplasias'
    elif letra == 'D' and num >= 50: return 'Cap_III_Sangue'
    elif letra == 'E': return 'Cap_IV_Endocrinas_Metabolicas'
    elif letra == 'F': return 'Cap_V_Transtornos_Mentais'
    elif letra == 'G': return 'Cap_VI_Sistema_Nervoso'
    elif letra == 'H' and num <= 59: return 'Cap_VII_Olho'
    elif letra == 'H' and num >= 60: return 'Cap_VIII_Ouvido'
    elif letra == 'I': return 'Cap_IX_Aparelho_Circulatorio'
    elif letra == 'J': return 'Cap_X_Aparelho_Respiratorio'
    elif letra == 'K': return 'Cap_XI_Aparelho_Digestivo'
    elif letra == 'L': return 'Cap_XII_Pele'
    elif letra == 'M': return 'Cap_XIII_Osteomuscular'
    elif letra == 'N': return 'Cap_XIV_Geniturinario'
    elif letra == 'O': return 'Cap_XV_Gravidez_Parto'
    elif letra == 'P': return 'Cap_XVI_Perinatal'
    elif letra == 'Q': return 'Cap_XVII_Malformacoes'
    elif letra == 'R': return 'Cap_XVIII_Sintomas_Sinais'
    elif letra in ['S', 'T']: return 'Cap_XIX_Lesoes_Envenenamento'
    elif letra in ['V', 'W', 'X', 'Y']: return 'Cap_XX_Causas_Externas'
    elif letra == 'Z': return 'Cap_XXI_Fatores_Saude'
    elif letra == 'U': return 'Cap_XXII_Especiais'
    return 'Cap_Outros'

# Mapeamento oficial de Quan et al. (2005) para o Índice de Comorbidade de Charlson
CHARLSON_CATEGORIAS_QUAN_2005 = {
    'charlson_infarto_miocardio': {'peso': 1, 'prefixos': ['I21', 'I22', 'I252']},
    'charlson_insuficiencia_cardiaca': {'peso': 1, 'prefixos': ['I099', 'I110', 'I130', 'I132', 'I255', 'I420', 'I425', 'I426', 'I427', 'I428', 'I429', 'I43', 'I50', 'P290']},
    'charlson_doenca_vascular_periferica': {'peso': 1, 'prefixos': ['I70', 'I71', 'I731', 'I738', 'I739', 'I771', 'I790', 'I792', 'K551', 'K558', 'K559', 'Z958', 'Z959']},
    'charlson_doenca_cerebrovascular': {'peso': 1, 'prefixos': ['G45', 'G46', 'H340'] + [f'I6{i}' for i in range(10)]},
    'charlson_demencia': {'peso': 1, 'prefixos': ['F00', 'F01', 'F02', 'F03', 'F051', 'G30', 'G311']},
    'charlson_doenca_pulmonar_cronica': {'peso': 1, 'prefixos': ['I278', 'I279', 'J40', 'J41', 'J42', 'J43', 'J44', 'J45', 'J46', 'J47', 'J60', 'J61', 'J62', 'J63', 'J64', 'J65', 'J66', 'J67', 'J684', 'J701', 'J703']},
    'charlson_doenca_reumatica': {'peso': 1, 'prefixos': ['M05', 'M06', 'M315', 'M32', 'M33', 'M34', 'M351', 'M353', 'M360']},
    'charlson_ulcera_peptica': {'peso': 1, 'prefixos': ['K25', 'K26', 'K27', 'K28']},
    'charlson_doenca_hepatica_leve': {'peso': 1, 'prefixos': ['B18', 'K700', 'K701', 'K702', 'K703', 'K709', 'K713', 'K714', 'K715', 'K717', 'K73', 'K74', 'K760', 'K762', 'K763', 'K764', 'K768', 'K769', 'Z944']},
    'charlson_diabetes_sem_complicacao': {'peso': 1, 'prefixos': ['E100', 'E101', 'E106', 'E108', 'E109', 'E110', 'E111', 'E116', 'E118', 'E119', 'E120', 'E121', 'E126', 'E128', 'E129', 'E130', 'E131', 'E136', 'E138', 'E139', 'E140', 'E141', 'E146', 'E148', 'E149']},
    'charlson_diabetes_com_complicacao': {'peso': 2, 'prefixos': ['E102', 'E103', 'E104', 'E105', 'E107', 'E112', 'E113', 'E114', 'E115', 'E117', 'E122', 'E123', 'E124', 'E125', 'E127', 'E132', 'E133', 'E134', 'E135', 'E137', 'E142', 'E143', 'E144', 'E145', 'E147']},
    'charlson_hemiplegia_paraplegia': {'peso': 2, 'prefixos': ['G041', 'G114', 'G801', 'G802', 'G81', 'G82', 'G830', 'G831', 'G832', 'G833', 'G834', 'G839']},
    'charlson_doenca_renal': {'peso': 2, 'prefixos': ['I120', 'I131', 'N032', 'N033', 'N034', 'N035', 'N036', 'N037', 'N052', 'N053', 'N054', 'N055', 'N056', 'N057', 'N18', 'N19', 'N250', 'Z490', 'Z491', 'Z492', 'Z940', 'Z992']},
    'charlson_neoplasia': {'peso': 2, 'prefixos': [f'C{i:02d}' for i in range(27)] + [f'C{i:02d}' for i in range(30, 35)] + [f'C{i:02d}' for i in range(37, 42)] + ['C43'] + [f'C{i:02d}' for i in range(45, 59)] + [f'C{i:02d}' for i in range(60, 77)] + [f'C{i:02d}' for i in range(81, 86)] + ['C88'] + [f'C{i:02d}' for i in range(90, 98)]},
    'charlson_doenca_hepatica_grave': {'peso': 3, 'prefixos': ['I850', 'I859', 'I864', 'I982', 'K704', 'K711', 'K721', 'K729', 'K765', 'K766', 'K767']},
    'charlson_tumor_solido_metastatico': {'peso': 6, 'prefixos': ['C77', 'C78', 'C79', 'C80']},
    'charlson_aids_hiv': {'peso': 6, 'prefixos': ['B20', 'B21', 'B22', 'B24']}
}

def calcular_indice_charlson(cids_lista):
    """Calcula o escore numérico de Charlson e flags individuais (Quan et al., 2005).
    
    Regras metodológicas:
    1. Códigos com 4 caracteres: correspondência estrita usando c.startswith(prefixo).
    2. Códigos truncados com 3 caracteres: atribuição conservadora a UMA categoria (a de menor peso),
       evitando dupla contagem artificial (ex: E11 -> sem complicação; K70 -> leve; I25 -> infarto).
    3. Hierarquia oficial Quan (2005): condição grave anula morbidade leve no mesmo eixo patológico
       (diabetes com complicação anula diabetes sem complicação; hepatopatia grave anula hepatopatia leve;
       metástase anula neoplasia primária).
    """
    flags = {cat: 0 for cat in CHARLSON_CATEGORIAS_QUAN_2005}
    
    for c in cids_lista:
        if len(c) >= 4:
            for cat, dados in CHARLSON_CATEGORIAS_QUAN_2005.items():
                for p in dados['prefixos']:
                    if c.startswith(p):
                        flags[cat] = 1
                        break
        else: # len(c) == 3
            # 1. Correspondência direta exata (quando o prefixo oficial tem 3 caracteres, ex: J44, C34, I21)
            direct = []
            for cat, dados in CHARLSON_CATEGORIAS_QUAN_2005.items():
                for p in dados['prefixos']:
                    if c.startswith(p):
                        direct.append((cat, dados['peso']))
                        break
            if direct:
                direct.sort(key=lambda x: x[1])
                flags[direct[0][0]] = 1
            else:
                # 2. Se o código de 3 caracteres for a raiz de prefixos de 4 caracteres (ex: E11, K70, I25)
                sub = []
                for cat, dados in CHARLSON_CATEGORIAS_QUAN_2005.items():
                    if any(p.startswith(c) for p in dados['prefixos']):
                        sub.append((cat, dados['peso']))
                if sub:
                    sub.sort(key=lambda x: x[1])
                    flags[sub[0][0]] = 1

    # Hierarquia oficial de exclusão Quan et al. (2005)
    if flags['charlson_diabetes_com_complicacao'] == 1:
        flags['charlson_diabetes_sem_complicacao'] = 0
    if flags['charlson_doenca_hepatica_grave'] == 1:
        flags['charlson_doenca_hepatica_leve'] = 0
    if flags['charlson_tumor_solido_metastatico'] == 1:
        flags['charlson_neoplasia'] = 0

    escore = sum(flags[cat] * CHARLSON_CATEGORIAS_QUAN_2005[cat]['peso'] for cat in flags)
    return escore, flags

def main():
    print("=" * 70)
    print("ETAPA 1: ENGENHARIA DE ATRIBUTOS E PREPARAÇÃO DO DATASET ESTRUTURADO")
    print("=" * 70)

    caminho_entrada = 'dataset_anonimizado.csv'
    if not os.path.exists(caminho_entrada):
        caminho_entrada = r"C:\Users\kerwa\Documents\HE-UFPel\TCC\dataset_anonimizado\dataset_anonimizado.csv"

    print(f"Lendo base consolidada: {caminho_entrada}...")
    df = pd.read_csv(caminho_entrada, sep=';', encoding='utf-8')
    print(f"-> Dimensão original: {df.shape[0]} linhas x {df.shape[1]} colunas.")

    # 1. Tratamento de transferências (elimina 683 colunas esparsas com datas)
    print("1. Processando transferências hospitalares...")
    def contar_transferencias(val):
        if pd.isna(val) or not str(val).strip(): return 0
        datas = re.findall(r'\d{2}/\d{2}/\d{4}', str(val))
        return len(datas) if datas else 1

    df['n_transferencias'] = df['transferencias_durante_a_internacao'].apply(contar_transferencias)
    df['teve_transferencia'] = (df['n_transferencias'] > 0).astype(int)

    # 2. Tratamento das unidades e especialidades percorridas
    print("2. Criando flags de unidades e especialidades críticas...")
    df['passou_uti'] = df['unidades_que_passou'].fillna('').apply(lambda x: int('UTI' in x.upper()))
    df['passou_emergencia'] = df['unidades_que_passou'].fillna('').apply(lambda x: int('URG' in x.upper()))
    df['passou_cirurgia'] = df['unidades_que_passou'].fillna('').apply(lambda x: int('CIRURGIA' in x.upper()))
    df['n_unidades_passou'] = df['unidades_que_passou'].fillna('').apply(lambda x: len([u for u in x.split(',') if u.strip()]))
    df['n_especialidades_passou'] = df['especialidades_que_passou'].fillna('').apply(lambda x: len([s for s in x.split(',') if s.strip()]))

    # 3. Tratamento dos CIDs (Capítulos da OMS + Escore de Charlson Quan 2005)
    print("3. Agrupando CIDs em Capítulos da OMS e calculando Índice de Charlson...")
    colunas_cid = ['cid_primario_internacao', 'cid_secundario_internacao', 'cid_principal_alta', 'cid_secundario_alta']
    df['todos_cids'] = df.apply(lambda r: extrair_cids(r, colunas_cid), axis=1)

    capitulos_lista = [
        'Cap_I_Infecciosas', 'Cap_II_Neoplasias', 'Cap_III_Sangue', 'Cap_IV_Endocrinas_Metabolicas',
        'Cap_V_Transtornos_Mentais', 'Cap_VI_Sistema_Nervoso', 'Cap_VII_Olho', 'Cap_VIII_Ouvido',
        'Cap_IX_Aparelho_Circulatorio', 'Cap_X_Aparelho_Respiratorio', 'Cap_XI_Aparelho_Digestivo',
        'Cap_XII_Pele', 'Cap_XIII_Osteomuscular', 'Cap_XIV_Geniturinario', 'Cap_XV_Gravidez_Parto',
        'Cap_XVI_Perinatal', 'Cap_XVII_Malformacoes', 'Cap_XVIII_Sintomas_Sinais',
        'Cap_XIX_Lesoes_Envenenamento', 'Cap_XX_Causas_Externas', 'Cap_XXI_Fatores_Saude', 'Cap_XXII_Especiais'
    ]
    for cap in capitulos_lista:
        df[cap] = df['todos_cids'].apply(lambda clist: int(any(mapear_capitulo_cid10(c) == cap for c in clist)))

    escores_charlson = []
    flags_charlson_lista = []
    for clist in df['todos_cids']:
        sc, flags_dict = calcular_indice_charlson(clist)
        escores_charlson.append(sc)
        flags_charlson_lista.append(flags_dict)

    df['escore_charlson'] = escores_charlson
    df = pd.concat([df, pd.DataFrame(flags_charlson_lista, index=df.index)], axis=1)

    # 4. Descarte de identificadores, datas e texto de alta dispersão
    colunas_remover = [
        'codigo_internacao', 'codigo_reinternacao_30_dias', 'data_reinternacao_30_dias',
        'data_admissao', 'data_alta', 'leito_internacao', 'leito_alta',
        'transferencias_durante_a_internacao', 'unidades_que_passou', 'especialidades_que_passou',
        'descricao_procedimentos', 'cid_primario_internacao', 'cid_secundario_internacao',
        'cid_principal_alta', 'cid_secundario_alta', 'todos_cids'
    ]
    df_estruturado = df.drop(columns=[col for col in colunas_remover if col in df.columns], errors='ignore')

    # 5. Salvamento do novo dataset estruturado
    caminho_saida = 'dataset_estruturado_tcc.csv'
    df_estruturado.to_csv(caminho_saida, sep=';', index=False, encoding='utf-8-sig')

    print(f"\n-> Sucesso! Novo dataset salvo em: {caminho_saida}")
    print(f"-> Dimensão final estruturada: {df_estruturado.shape[0]} internações x {df_estruturado.shape[1]} colunas.")
    print("=" * 70)

if __name__ == '__main__':
    main()
