import os
import re
import json
import unicodedata
import streamlit as st
import pandas as pd
import geopandas as gpd
from shapely import wkt
from shapely.geometry import mapping
import folium
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go

# ==============================================================================
# 1. CONFIGURAÇÃO DA PÁGINA E ESTILO (LAYOUT FIEL AO MODELO)
# ==============================================================================
st.set_page_config(
    page_title="Resiliência do SIN-RS: Impacto das Enchentes de 2024",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2.8rem;
        padding-bottom: 1rem;
        padding-left: 1.4rem;
        padding-right: 1.4rem;
    }
    .header-box {
        background: linear-gradient(90deg, #000B58 0%, #0A2472 100%);
        color: #FFFFFF;
        height: 54px;
        padding: 0 18px;
        border-radius: 12px;
        font-size: 19px;
        font-weight: 700;
        letter-spacing: 0.2px;
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        box-shadow: 0 3px 10px rgba(0, 11, 88, 0.20);
        margin-bottom: 12px;
    }
    .card-title {
        font-size: 16.5px;
        font-weight: 700;
        color: #0F172A;
        text-align: center;
        margin-bottom: 6px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.07);
        background-color: #FFFFFF;
    }
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        min-height: 40px;
        height: 40px;
        font-size: 14px;
    }
    div[data-testid="stSegmentedControl"] button {
        font-size: 14px !important;
        min-height: 38px !important;
    }
</style>
""", unsafe_allow_html=True)

for key, default in [
    ('ultima_sub_clicada', None),
    ('filtro_circuitos', ()),
    ('filtro_barras', ()),
]:
    if key not in st.session_state:
        st.session_state[key] = default

PALETA_CORES = (
    px.colors.qualitative.Plotly
    + px.colors.qualitative.D3
    + px.colors.qualitative.Set2
    + px.colors.qualitative.Dark24
)

def norm_texto(s):
    txt = ''.join(
        c for c in unicodedata.normalize('NFD', str(s))
        if unicodedata.category(c) != 'Mn'
    ).upper().strip()
    return re.sub(r'\s+', ' ', txt)

def canon_id(val):
    if pd.isna(val):
        return None
    parts = str(val).strip().split('-')
    if len(parts) != 3:
        return None
    try:
        a, b, nc = int(float(parts[0])), int(float(parts[1])), int(float(parts[2]))
        if a == 0 or b == 0:
            return None
        return f"{min(a, b)}-{max(a, b)}-{nc}"
    except ValueError:
        return None

def parse_circ_tokens(name):
    s = str(name).strip().upper()
    s = re.sub(r'^(LT|TR)\s+', '', s)
    m = re.match(r'^(.+?-?[A-Z]{2}\d{3})\s*-\s*(.+?-?[A-Z]{2}\d{3})\s*-\s*(\d+)$', s)
    if m:
        b1 = re.sub(r'\s+', '', m.group(1))
        b2 = re.sub(r'\s+', '', m.group(2))
        return (tuple(sorted([b1, b2])), int(m.group(3)))
    return None

def formatar_periodo_curto(p):
    p = str(p).strip()
    m = re.match(r'^(\d{2}/[a-zA-Z]{3})\s+(\d{2}:\d{2})\s*-\s*(\d{2}/[a-zA-Z]{3})\s+(\d{2}:\d{2})$', p)
    if m:
        d1, h1, d2, h2 = m.groups()
        return f"{d1} {h1}-{h2}" if d1 == d2 else f"{d1} {h1}-{d2} {h2}"
    return p

def ordenar_areas(areas):
    """Ordena o filtro de área: Todos -> RS -> SC -> PR (525 kV -> 230 kV -> demais)."""
    def chave_ordem(nome):
        n = str(nome).strip().upper()
        if n.startswith("RS"):
            grupo = 0
        elif n.startswith("SC"):
            grupo = 1
        elif n.startswith("PR"):
            grupo = 2
        else:
            grupo = 3
        if "525" in n:
            sub = 0
        elif "230" in n and "AUTOPRODUTORES" not in n:
            sub = 1
        else:
            sub = 2
        return (grupo, sub, n)
    return ["Todos"] + sorted(areas, key=chave_ordem)

def round_coords(obj, ndigits=4):
    if isinstance(obj, (list, tuple)):
        if obj and isinstance(obj[0], (int, float)):
            return [round(x, ndigits) for x in obj]
        return [round_coords(x, ndigits) for x in obj]
    return obj

def geom_to_compact_geojson(geom, ndigits=4):
    m = mapping(geom)
    if "coordinates" in m:
        m["coordinates"] = round_coords(m["coordinates"], ndigits)
    elif "geometries" in m:
        for g in m["geometries"]:
            if "coordinates" in g:
                g["coordinates"] = round_coords(g["coordinates"], ndigits)
    return m

def extrair_circuitos_selecionados(sel_state):
    if not sel_state:
        return ()
    selection = sel_state.get("selection", {}) if isinstance(sel_state, dict) else getattr(sel_state, "selection", {})
    points = selection.get("points", []) if isinstance(selection, dict) else getattr(selection, "points", [])
    ids = []
    for p in points:
        if not isinstance(p, dict):
            continue
        cd = p.get("customdata")
        if isinstance(cd, (list, tuple)) and len(cd) > 0:
            ids.append(str(cd[0]))
    return tuple(dict.fromkeys(ids))

LEGEND_HTML = """
<div style="
    position: fixed;
    bottom: 24px;
    left: 12px;
    z-index: 9999;
    background-color: rgba(255, 255, 255, 0.94);
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 8px 11px;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 11.5px;
    color: #0F172A;
    box-shadow: 0 2px 6px rgba(0,0,0,0.18);
    line-height: 1.55;
    pointer-events: none;
">
    <div style="font-weight: 700; margin-bottom: 4px; font-size: 12px; color: #000B58;">Legenda</div>
    <div style="display:flex; align-items:center; gap:7px;">
        <span style="display:inline-block; width:20px; height:3.5px; background:#D62728;"></span>
        <span>LT 525 kV (Operacional)</span>
    </div>
    <div style="display:flex; align-items:center; gap:7px;">
        <span style="display:inline-block; width:20px; height:2.5px; background:#2CA02C;"></span>
        <span>LT 230 kV (Operacional)</span>
    </div>
    <div style="display:flex; align-items:center; gap:7px;">
        <span style="display:inline-block; width:20px; height:0; border-top:2.5px dashed #475569;"></span>
        <span>LT Planejada</span>
    </div>
    <div style="display:flex; align-items:center; gap:7px;">
        <span style="display:inline-block; width:20px; height:4.5px; background:#FFD700; border:0.5px solid #B45309;"></span>
        <span>LT Indisponível (Cenário)</span>
    </div>
    <div style="display:flex; align-items:center; gap:7px;">
        <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#1F77B4; margin-left:5px; margin-right:5px;"></span>
        <span>SE Existente</span>
    </div>
    <div style="display:flex; align-items:center; gap:7px;">
        <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#D62728; margin-left:5px; margin-right:5px;"></span>
        <span>SE Planejada</span>
    </div>
    <div style="display:flex; align-items:center; gap:7px;">
        <span style="display:inline-block; width:10px; height:10px; border-radius:50%; background:#FFD700; border:1.5px solid #000; margin-left:5px; margin-right:5px;"></span>
        <span>SE / Usina Indisponível</span>
    </div>
    <div style="display:flex; align-items:center; gap:7px;">
        <span style="display:inline-block; width:16px; height:11px; background:rgba(0,136,255,0.35); border:1px solid #0088ff; margin-left:2px; margin-right:2px;"></span>
        <span>Mancha de Inundação</span>
    </div>
</div>
"""

# ==============================================================================
# 2. CARREGAMENTO E PRÉ-COMPUTAÇÃO TOTAL (RODA 1 ÚNICA VEZ NO CACHE)
# ==============================================================================
@st.cache_data(show_spinner="Carregando e otimizando base de dados do SIN-RS...")
def load_all_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pasta_dados_rel = os.path.join(base_dir, "dados")

    if os.path.isdir(pasta_dados_rel):
        pasta_bi = pasta_dados_rel
        pasta_mapa = pasta_dados_rel
    else:
        pasta_bi = r"C:\Users\Gustavo\OneDrive\TCC - Gustavo Friol\BI"
        pasta_mapa = r"C:\Users\Gustavo\OneDrive\TCC - Gustavo Friol\BI\EXTRAS\Mapa"

    # --- 1. Mapa (dMapa.xlsx em BI) e Mancha pré-serializados em JSON compacto ---
    df_attr = pd.read_excel(
        os.path.join(pasta_bi, "dMapa.xlsx"),
        sheet_name='Planilha1'
    ).dropna(subset=['wkt_geom']).copy()
    df_attr['geometry'] = df_attr['wkt_geom'].apply(wkt.loads)
    gdf_grid = gpd.GeoDataFrame(df_attr, geometry='geometry', crs="EPSG:4326")

    gdf_mancha = gpd.read_file(os.path.join(pasta_mapa, "mancha_enchente_simplificada.geojson"))
    mancha_str = json.dumps({
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": geom_to_compact_geojson(g, 4), "properties": {}}
            for g in gdf_mancha.geometry
            if g is not None and not g.is_empty
        ]
    }, separators=(',', ':'))

    # --- 2. Dimensões ---
    df_barras = pd.read_excel(os.path.join(pasta_bi, "dBarras.xlsx"), sheet_name='Planilha1')
    df_circuitos = pd.read_excel(os.path.join(pasta_bi, "dCircuitos.xlsx"), sheet_name='dCircuitos')
    df_areas = pd.read_excel(os.path.join(pasta_bi, "dCircuitos.xlsx"), sheet_name='dAreas')
    df_circuitos = pd.merge(df_circuitos, df_areas, on='Área', how='left', suffixes=('', '_AreaNome'))
    col_area_nome = 'Nome_AreaNome' if 'Nome_AreaNome' in df_circuitos.columns else 'Área'
    df_circuitos[col_area_nome] = df_circuitos[col_area_nome].astype(str).str.strip()

    df_crono = pd.read_excel(os.path.join(pasta_bi, "dCronologia.xlsx"))
    df_crono['Período'] = df_crono['Período'].astype(str).str.strip()
    df_crono['Periodo_Curto'] = df_crono['Período'].apply(formatar_periodo_curto)
    df_crono['Chave_Crono'] = (
        df_crono['Cenário'].astype(str).apply(norm_texto)
        + "-"
        + df_crono['Patamar de Carga'].astype(str).apply(norm_texto)
    )
    df_crono = df_crono.sort_values('Indice').reset_index(drop=True)
    indices_full = df_crono['Indice'].tolist()
    cenarios_unicos = df_crono['Cenário'].unique().tolist()

    x_multi = [df_crono["Cenário"].tolist(), df_crono["Periodo_Curto"].tolist()]
    custom_info = list(zip(
        df_crono["Cenário"].tolist(),
        df_crono["Patamar de Carga"].tolist(),
        df_crono["Período"].tolist()
    ))
    cens_list = df_crono["Cenário"].tolist()
    vlines_x = [i - 0.5 for i in range(1, len(cens_list)) if cens_list[i] != cens_list[i - 1]]

    # --- 3. Ponte fEventos -> dCircuitos -> Mapa ---
    df_eventos = pd.read_excel(os.path.join(pasta_bi, "fEventos.xlsx"), sheet_name='Sheet1')
    df_eventos['_Cenario_Norm'] = df_eventos['Cenário'].apply(norm_texto)

    df_circuitos['CANON_ID'] = df_circuitos['DE-PARA-NC'].apply(canon_id)
    nome_to_id = {}
    tokens_to_id = {}
    for _, r in df_circuitos.dropna(subset=['CANON_ID']).iterrows():
        nome_to_id[str(r['Nome']).strip().upper()] = r['CANON_ID']
        tok = parse_circ_tokens(r['Nome'])
        if tok:
            tokens_to_id[tok] = r['CANON_ID']

    def map_ev_to_id(nome):
        k = str(nome).strip().upper()
        if k in nome_to_id:
            return nome_to_id[k]
        return tokens_to_id.get(parse_circ_tokens(k), None)

    df_eventos['CANON_ID'] = df_eventos['Nome (dCircuitos)'].apply(map_ev_to_id)

    manual_map_fixes = {
        'LT 230 KV LAJEADO 2 - LAJEADO 3, C1': '1218-9783-1',
        'LT 230 KV CIDADE INDUSTRIAL - SIDERURGICA RIOGRANDENSE, C1': '1258-1273-1',
    }
    gdf_grid['CANON_ID'] = gdf_grid.apply(
        lambda r: manual_map_fixes.get(norm_texto(r['Nome']), canon_id(r.get('DE-PARA-NC'))),
        axis=1
    )

    ev_por_cenario = {}
    for cen_norm, grp in df_eventos.groupby('_Cenario_Norm'):
        ids_linhas = set(grp.loc[grp['Tipo'] == 'Linha', 'CANON_ID'].dropna().tolist())
        nomes_usinas = [
            re.sub(r'\b(UHE|SE)\b|\+', '', norm_texto(x)).strip()
            for x in grp.loc[grp['Tipo'] == 'Usina', 'Equipamento'].dropna().tolist()
        ]
        ev_por_cenario[cen_norm] = {
            'ids_linhas': ids_linhas,
            'nomes_usinas': [u for u in nomes_usinas if u],
        }

    linhas_base = []
    pontos_lista = []
    for _, item in gdf_grid.iterrows():
        geom = item.geometry
        nome_ativo = str(item['Nome']).strip()
        is_p = str(item['Status']).strip() == "Planejada"
        tensao_val = item['Tensao']
        try:
            tensao_num = int(float(tensao_val))
        except (ValueError, TypeError):
            tensao_num = 0

        if geom.geom_type in ('LineString', 'MultiLineString'):
            base_color = "#D62728" if tensao_num == 525 else ("#2CA02C" if tensao_num == 230 else "#7F7F7F")
            base_weight = 3.5 if tensao_num == 525 else 2.2
            linhas_base.append({
                "geom": geom_to_compact_geojson(geom, 4),
                "nome": nome_ativo,
                "tensao": str(tensao_val),
                "canon_id": item['CANON_ID'] or "",
                "is_p": is_p,
                "base_color": base_color,
                "base_weight": base_weight,
            })
        elif geom.geom_type == 'Point':
            pontos_lista.append({
                "lat": round(geom.y, 4),
                "lon": round(geom.x, 4),
                "nome": nome_ativo,
                "nome_norm": norm_texto(nome_ativo),
                "is_p": is_p,
            })

    # Pré-serializa as camadas JSON de cada cenário 1 única vez
    camadas_por_cenario = {}
    for cen in cenarios_unicos:
        cen_norm = norm_texto(cen)
        ev_info = ev_por_cenario.get(cen_norm, {'ids_linhas': set(), 'nomes_usinas': []})
        ids_indisp = ev_info['ids_linhas']
        usinas_indisp = ev_info['nomes_usinas']

        feats_op = []
        feats_indisp = []
        for lb in linhas_base:
            if lb["canon_id"] and lb["canon_id"] in ids_indisp:
                feats_indisp.append({
                    "type": "Feature",
                    "geometry": lb["geom"],
                    "properties": {
                        "tooltip_txt": f"{lb['nome']} ({lb['tensao']} kV) — INDISPONÍVEL ({cen})"
                    }
                })
            else:
                feats_op.append({
                    "type": "Feature",
                    "geometry": lb["geom"],
                    "properties": {
                        "base_color": lb["base_color"],
                        "base_weight": lb["base_weight"],
                        "is_p": lb["is_p"],
                        "tooltip_txt": f"{lb['nome']} ({lb['tensao']} kV) — Operacional"
                    }
                })

        camadas_por_cenario[cen_norm] = {
            "fc_op_str": json.dumps({"type": "FeatureCollection", "features": feats_op}, separators=(',', ':')) if feats_op else None,
            "fc_indisp_str": json.dumps({"type": "FeatureCollection", "features": feats_indisp}, separators=(',', ':')) if feats_indisp else None,
            "usinas_indisp": usinas_indisp,
        }

    # Lookup O(1) por subestação
    col_se = 'Nome SE (banco de dado externo)' if 'Nome SE (banco de dado externo)' in df_barras.columns else 'Nome'
    se_norm_series = df_barras[col_se].astype(str).apply(norm_texto)
    nome_b_norm_series = df_barras['Nome'].astype(str).apply(norm_texto)

    se_lookup = {}
    for pt in pontos_lista:
        nome_se = pt["nome"]
        n_norm = pt["nome_norm"]
        ids_barras = tuple(df_barras.loc[
            se_norm_series.str.contains(n_norm, na=False, regex=False) |
            nome_b_norm_series.str.contains(n_norm, na=False, regex=False),
            'ID barra'
        ].unique().tolist())
        ids_circs = tuple(df_circuitos.loc[
            df_circuitos['Barra DE'].isin(ids_barras) | df_circuitos['Barra PARA'].isin(ids_barras),
            'DE-PARA-NC'
        ].dropna().astype(str).unique().tolist())
        se_lookup[nome_se] = (ids_barras, ids_circs)

    # --- 4. Fatos pré-pivotados e acréscimo pré-calculado ---
    path_ct = os.path.join(pasta_bi, "Carregamento e Tensão.xlsx")
    df_fluxos = pd.read_excel(path_ct, sheet_name='fFluxos')
    df_tensoes = pd.read_excel(path_ct, sheet_name='fTensoes')

    col_estado = next((c for c in df_tensoes.columns if norm_texto(c) == 'ESTADO'), None)
    if col_estado:
        df_tensoes = df_tensoes[df_tensoes[col_estado].astype(str).str.strip().str.upper() == 'LIG']

    for df in [df_fluxos, df_tensoes]:
        df['_Cenario_Norm'] = df['Cenário'].astype(str).apply(norm_texto)
        df['Chave_Crono'] = (
            df['_Cenario_Norm']
            + "-"
            + df['Patamar de Carga'].astype(str).apply(norm_texto)
        )

    df_f = pd.merge(df_fluxos, df_crono[['Chave_Crono', 'Indice']], on='Chave_Crono', how='inner')
    df_f['DE-PARA-NC'] = df_f['DE-PARA-NC'].astype(str)
    df_c_dedup = df_circuitos[['DE-PARA-NC', col_area_nome, 'Tipo']].drop_duplicates('DE-PARA-NC').copy()
    df_c_dedup['DE-PARA-NC'] = df_c_dedup['DE-PARA-NC'].astype(str)
    df_f = pd.merge(df_f, df_c_dedup, on='DE-PARA-NC', how='left')

    piv_fluxos = (
        df_f.drop_duplicates(subset=['DE-PARA-NC', 'Indice'])
        .pivot(index='Indice', columns='DE-PARA-NC', values='Carregamento %')
        .reindex(indices_full)
    )

    meta_fluxos = (
        df_f.groupby('DE-PARA-NC', as_index=False)
        .agg(
            Nome_ANAREDE=('Nome ANAREDE', 'first'),
            Tipo=('Tipo', 'first'),
            Area=(col_area_nome, 'first'),
            Max_Geral=('Carregamento %', 'max')
        )
    )
    max_c1 = (
        df_f[df_f['_Cenario_Norm'] == 'CENARIO 1']
        .groupby('DE-PARA-NC', as_index=False)['Carregamento %']
        .max()
        .rename(columns={'Carregamento %': 'Max_C1'})
    )
    meta_fluxos = pd.merge(meta_fluxos, max_c1, on='DE-PARA-NC', how='left')
    meta_fluxos['Variacao_pp'] = (meta_fluxos['Max_Geral'] - meta_fluxos['Max_C1']).round(1)
    meta_fluxos['Area'] = meta_fluxos['Area'].fillna('Outros').astype(str)
    meta_fluxos['Nome_ANAREDE'] = meta_fluxos['Nome_ANAREDE'].astype(str)

    df_t = pd.merge(df_tensoes, df_crono[['Chave_Crono', 'Indice']], on='Chave_Crono', how='inner')
    col_id_barra = next((c for c in ['ID barra', 'Barra', 'Num_Barra', 'Num'] if c in df_t.columns), df_t.columns[0])
    col_tensao_val = next((c for c in ['Tensao_mod', 'Tensão', 'Tensao', 'V (pu)', 'pu'] if c in df_t.columns), None)

    df_t = pd.merge(
        df_t,
        df_barras[['ID barra', 'Nome']].drop_duplicates('ID barra'),
        left_on=col_id_barra,
        right_on='ID barra',
        how='left',
        suffixes=('', '_dBarras')
    )
    col_nome_barra = 'Nome_dBarras' if 'Nome_dBarras' in df_t.columns else 'Nome'
    df_t[col_nome_barra] = df_t[col_nome_barra].fillna(df_t[col_id_barra].astype(str)).astype(str)

    piv_tensoes = (
        df_t.drop_duplicates(subset=[col_id_barra, 'Indice'])
        .pivot(index='Indice', columns=col_id_barra, values=col_tensao_val)
        .reindex(indices_full)
    ) if col_tensao_val else pd.DataFrame(index=indices_full)

    meta_tensoes = (
        df_t.groupby(col_id_barra, as_index=False)
        .agg(
            Nome_Barra=(col_nome_barra, 'first'),
            Min_Tensao=(col_tensao_val, 'min')
        )
        .rename(columns={col_id_barra: 'ID_Barra'})
        .sort_values('Min_Tensao', ascending=True)
    ) if col_tensao_val else pd.DataFrame(columns=['ID_Barra', 'Nome_Barra', 'Min_Tensao'])

    # Ordenação customizada: Todos -> RS -> SC -> PR
    areas_unicas = [
    str(a).strip()
    for a in df_circuitos[col_area_nome].dropna().unique().tolist()
    if str(a).strip() and str(a).strip().lower() != 'nan']

    areas_disponiveis = ordenar_areas(areas_unicas)

    return {
        "mancha_str": mancha_str,
        "pontos_lista": pontos_lista,
        "camadas_por_cenario": camadas_por_cenario,
        "se_lookup": se_lookup,
        "piv_fluxos": piv_fluxos,
        "meta_fluxos": meta_fluxos,
        "piv_tensoes": piv_tensoes,
        "meta_tensoes": meta_tensoes,
        "cenarios_unicos": cenarios_unicos,
        "areas_disponiveis": areas_disponiveis,
        "x_multi": x_multi,
        "custom_info": custom_info,
        "vlines_x": vlines_x,
    }

data = load_all_data()
cenarios_unicos = data["cenarios_unicos"]

if 'cenario_mapa' not in st.session_state:
    st.session_state.cenario_mapa = cenarios_unicos[-1]

# ==============================================================================
# 3. CONSTRUTOR DE MAPA E GRÁFICOS EM CACHE
# ==============================================================================
def build_folium_map(_data, cenario_norm):
    camadas = _data["camadas_por_cenario"][cenario_norm]
    m = folium.Map(
        location=[-29.7, -52.0],
        zoom_start=7,
        tiles="OpenStreetMap",
        prefer_canvas=True
    )

    folium.GeoJson(
        _data["mancha_str"],
        name="Mancha de Inundação",
        style_function=lambda x: {
            'fillColor': '#0088ff',
            'color': '#0088ff',
            'weight': 1,
            'fillOpacity': 0.35
        }
    ).add_to(m)

    if camadas["fc_op_str"]:
        folium.GeoJson(
            camadas["fc_op_str"],
            name="Linhas Operacionais",
            style_function=lambda f: {
                'color': f['properties']['base_color'],
                'weight': f['properties']['base_weight'],
                'dashArray': '8, 8' if f['properties']['is_p'] else None,
                'opacity': 0.85,
            },
            tooltip=folium.GeoJsonTooltip(fields=['tooltip_txt'], aliases=[''], labels=False)
        ).add_to(m)

    if camadas["fc_indisp_str"]:
        folium.GeoJson(
            camadas["fc_indisp_str"],
            name="Linhas Indisponíveis",
            style_function=lambda f: {
                'color': '#FFD700',
                'weight': 5.5,
                'opacity': 1.0,
            },
            tooltip=folium.GeoJsonTooltip(fields=['tooltip_txt'], aliases=[''], labels=False)
        ).add_to(m)

    usinas_indisp = camadas["usinas_indisp"]
    for pt in _data["pontos_lista"]:
        se_indisp = any(u in pt["nome_norm"] for u in usinas_indisp)
        cor_pt = "#FFD700" if se_indisp else ("#D62728" if pt["is_p"] else "#1F77B4")
        folium.CircleMarker(
            [pt["lat"], pt["lon"]],
            radius=5.5 if se_indisp else 4.5,
            color="#000000" if se_indisp else cor_pt,
            weight=1.5 if se_indisp else 1,
            fill=True,
            fill_color=cor_pt,
            fill_opacity=0.9,
            popup=pt["nome"],
            tooltip=f"{pt['nome']} ({'INDISPONÍVEL' if se_indisp else 'Operacional'})"
        ).add_to(m)

    m.get_root().html.add_child(folium.Element(LEGEND_HTML))
    return m

def montar_figura_linhas(_data, piv, ids_colunas, nomes_legenda, titulo_y, unidade, limites_h, altura=355):
    fig = go.Figure()
    x_multi = _data["x_multi"]
    custom_info = _data["custom_info"]

    fig.add_trace(go.Scatter(
        x=x_multi,
        y=[None] * len(custom_info),
        mode="lines",
        showlegend=False,
        hoverinfo="skip"
    ))

    pares = sorted(zip(ids_colunas, nomes_legenda), key=lambda t: t[1])
    for idx_cor, (col_id, nome_s) in enumerate(pares):
        if col_id not in piv.columns:
            continue
        cor = PALETA_CORES[idx_cor % len(PALETA_CORES)]
        fig.add_trace(go.Scatter(
            x=x_multi,
            y=piv[col_id].tolist(),
            mode="lines+markers",
            name=nome_s,
            line=dict(color=cor, width=2.2),
            marker=dict(size=4.5),
            connectgaps=False,
            customdata=custom_info,
            hovertemplate=(
                f"<b>{nome_s}</b><br>"
                "%{customdata[0]} (%{customdata[1]})<br>"
                "Período: %{customdata[2]}<br>"
                f"{titulo_y}: %{{y:.2f}} {unidade}<extra></extra>"
            )
        ))

    for lim in limites_h:
        fig.add_hline(y=lim, line_dash="dash", line_color="#1E293B", line_width=1.2)

    for vx in _data["vlines_x"]:
        fig.add_vline(x=vx, line_width=1, line_dash="dot", line_color="rgba(100, 116, 139, 0.45)")

    fig.update_xaxes(
        type="multicategory",
        showdividers=True,
        dividercolor="rgba(100, 116, 139, 0.5)",
        dividerwidth=1,
        tickangle=-35,
        tickfont=dict(size=11, color="#1E293B"),
    )
    fig.update_yaxes(
        title_font=dict(size=13.5, color="#1E293B"),
        tickfont=dict(size=12, color="#1E293B"),
    )
    fig.update_layout(
        template="plotly_white",
        height=altura,
        font=dict(size=12.5, color="#1E293B"),
        margin=dict(l=12, r=14, t=10, b=10),
        xaxis_title=None,
        yaxis_title=titulo_y,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title=None,
            font=dict(size=11.5)
        ),
        hoverlabel=dict(font_size=13),
        hovermode="closest"
    )
    return fig

@st.cache_data(show_spinner=False)
def build_fig_tensao(_data, filtro_barras_tuple):
    meta_t = _data["meta_tensoes"]
    if meta_t.empty:
        return None
    sub = meta_t[meta_t['ID_Barra'].isin(filtro_barras_tuple)] if filtro_barras_tuple else meta_t.head(25)
    if sub.empty:
        return None
    return montar_figura_linhas(
        _data,
        _data["piv_tensoes"],
        sub['ID_Barra'].tolist(),
        sub['Nome_Barra'].tolist(),
        titulo_y='Tensão [pu]',
        unidade='pu',
        limites_h=[0.95, 1.05],
        altura=355
    )

@st.cache_data(show_spinner=False)
def build_fig_carregamento(_data, tipo_sel, area_sel, filtro_circ_tuple, circ_clicados_tuple):
    meta_f = _data["meta_fluxos"]
    sub = meta_f
    if tipo_sel:
        sub = sub[sub['Tipo'] == tipo_sel]
    if area_sel != "Todos":
        sub = sub[sub['Area'] == area_sel]
    if filtro_circ_tuple:
        sub = sub[sub['DE-PARA-NC'].isin(filtro_circ_tuple)]
    if circ_clicados_tuple:
        sub_c = sub[sub['DE-PARA-NC'].isin(circ_clicados_tuple)]
        if not sub_c.empty:
            sub = sub_c
    elif not filtro_circ_tuple and len(sub) > 25:
        sub = sub.nlargest(25, 'Max_Geral')

    if sub.empty:
        return None

    return montar_figura_linhas(
        _data,
        _data["piv_fluxos"],
        sub['DE-PARA-NC'].tolist(),
        sub['Nome_ANAREDE'].tolist(),
        titulo_y='Carregamento [%]',
        unidade='%',
        limites_h=[100],
        altura=355
    )

@st.cache_data(show_spinner=False)
def build_fig_variacao(_data, tipo_sel, area_sel, filtro_circ_tuple):
    meta_f = _data["meta_fluxos"]
    sub = meta_f.dropna(subset=['Variacao_pp'])
    if tipo_sel:
        sub = sub[sub['Tipo'] == tipo_sel]
    if area_sel != "Todos":
        sub = sub[sub['Area'] == area_sel]
    if filtro_circ_tuple:
        sub = sub[sub['DE-PARA-NC'].isin(filtro_circ_tuple)]
    if sub.empty:
        return None

    df_var = sub.nlargest(25, 'Variacao_pp').sort_values('Variacao_pp', ascending=True)

    fig_var = px.bar(
        df_var,
        x='Variacao_pp',
        y='Nome_ANAREDE',
        color='Area',
        orientation='h',
        text='Variacao_pp',
        custom_data=['DE-PARA-NC'],
        template="plotly_white"
    )
    fig_var.update_traces(
        textposition='outside',
        textfont=dict(size=12.5, color="#0F172A"),
        cliponaxis=False,
        selected=dict(marker=dict(opacity=1.0)),
        unselected=dict(marker=dict(opacity=0.35)),
    )
    fig_var.update_xaxes(tickfont=dict(size=12, color="#1E293B"))
    fig_var.update_yaxes(tickfont=dict(size=12, color="#1E293B"))
    fig_var.update_layout(
        height=445,
        clickmode='event+select',
        font=dict(size=12.5, color="#1E293B"),
        margin=dict(l=12, r=48, t=10, b=10),
        xaxis_title=None,
        yaxis_title=None,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title=None,
            font=dict(size=12)
        ),
        hoverlabel=dict(font_size=13)
    )
    return fig_var

# ==============================================================================
# 4. FRAGMENTO DA COLUNA DIREITA (FILTROS + CLIQUE NAS BARRAS SEM RECARREGAR MAPA)
# ==============================================================================
@st.fragment
def render_coluna_direita(sub_ativa, filtro_circ):
    f_cen, f_tipo, f_area = st.columns([1.15, 1.05, 1.6], vertical_alignment="center")

    with f_cen:
        novo_cen = st.selectbox(
            "Cenário no Mapa",
            cenarios_unicos,
            index=cenarios_unicos.index(st.session_state.cenario_mapa),
            label_visibility="collapsed"
        )
        if novo_cen != st.session_state.cenario_mapa:
            st.session_state.cenario_mapa = novo_cen
            st.rerun(scope="app")

    with f_tipo:
        tipo_sel = st.segmented_control(
            "Equipamento",
            options=["Linha", "Trafo"],
            default="Linha",
            key="filtro_tipo_equip",
            label_visibility="collapsed"
        )

    with f_area:
        area_sel = st.selectbox(
            "Área",
            data["areas_disponiveis"],
            key="filtro_area_eletrica",
            label_visibility="collapsed"
        )

    bar_key = f"chart_var_{sub_ativa or 'todas'}"
    circ_clicados = extrair_circuitos_selecionados(st.session_state.get(bar_key))

    # Card 1: Evolução Cronológica do Carregamento
    with st.container(border=True):
        st.markdown('<div class="card-title">Evolução Cronológica do Carregamento</div>', unsafe_allow_html=True)
        fig_carg = build_fig_carregamento(data, tipo_sel, area_sel, filtro_circ, circ_clicados)
        if fig_carg is not None:
            st.plotly_chart(fig_carg, use_container_width=True)
        else:
            st.warning("Sem dados de carregamento para o filtro atual.")

    # Card 2: Acréscimo Máximo de Carregamento (p.p.) — Frente ao Cenário 1
    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Acréscimo Máximo de Carregamento (p.p.) — Frente ao Cenário 1</div>',
            unsafe_allow_html=True
        )
        fig_var = build_fig_variacao(data, tipo_sel, area_sel, filtro_circ)
        if fig_var is not None:
            st.plotly_chart(
                fig_var,
                key=bar_key,
                on_select="rerun",
                selection_mode="points",
                use_container_width=True
            )
        else:
            st.warning("Sem dados para calcular o acréscimo de carregamento.")

# ==============================================================================
# 5. LAYOUT PRINCIPAL (1 ÚNICO CICLO POR CLIQUE NA SUBESTAÇÃO)
# ==============================================================================
col_esq, col_dir = st.columns([1, 1], gap="medium")

# -------------------- COLUNA ESQUERDA: TÍTULO + MAPA + TENSÃO --------------------
with col_esq:
    st.markdown(
        '<div class="header-box">Resiliência do SIN-RS: Impacto das Enchentes de 2024 - Fluxo e Tensão</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):
        cenario_norm = norm_texto(st.session_state.cenario_mapa)
        m = build_folium_map(data, cenario_norm)

        mapa_data = st_folium(
            m,
            key=f"mapa_{cenario_norm}",
            use_container_width=True,
            height=475,
            returned_objects=["last_object_clicked_popup"]
        )

        popup_atual = mapa_data.get("last_object_clicked_popup")
        if popup_atual and popup_atual in data["se_lookup"] and popup_atual != st.session_state.ultima_sub_clicada:
            ids_b, ids_c = data["se_lookup"][popup_atual]
            st.session_state.ultima_sub_clicada = popup_atual
            st.session_state.filtro_barras = ids_b
            st.session_state.filtro_circuitos = ids_c

    # Card 2: Evolução Cronológica da Tensão
    with st.container(border=True):
        st.markdown('<div class="card-title">Evolução Cronológica da Tensão</div>', unsafe_allow_html=True)
        fig_tensao = build_fig_tensao(data, st.session_state.filtro_barras)
        if fig_tensao is not None:
            st.plotly_chart(fig_tensao, use_container_width=True)
        else:
            st.warning("Sem dados de tensão para o filtro atual.")

# -------------------- COLUNA DIREITA: FILTROS + CARREGAMENTO + BARRAS --------------------
with col_dir:
    render_coluna_direita(st.session_state.ultima_sub_clicada, st.session_state.filtro_circuitos)