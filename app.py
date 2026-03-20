
import streamlit as st
import pandas as pd
import numpy as np
import re
import unicodedata
from difflib import get_close_matches

st.set_page_config(page_title="Agente de mercado | Bajío + Centro", page_icon="📊", layout="wide")

CSV_FILE = "market_data_bajio_centro_clean.csv"

FORBIDDEN_PATTERNS = [
    "fuente", "fuentes", "source", "sources", "archivo", "excel", "csv",
    "tabla completa", "hoja", "sheet", "celda", "celdas", "formula", "fórmula",
    "raw data", "base original", "documento", "traza", "origen del dato",
    "de donde sale", "de dónde sale", "source file", "file", "workbook"
]

METRIC_SYNONYMS = {
    "vacancy": ["vacancy", "vacancia", "tasa de vacancia", "vacancy rate", "vacancy %"],
    "occupancy": ["ocupacion", "ocupación", "occupancy", "tasa de ocupacion", "tasa de ocupación", "ocupado"],
    "asking_price": ["renta", "renta asking", "asking rent", "asking price", "precio", "asking price sf/yr"],
    "inventory_sf": ["inventario", "inventory", "inventory sf", "inventario sf", "sf total", "stock"],
    "inventory_share": ["representa", "participacion", "participación", "share", "porcentaje", "mix"],
    "net_absorption": ["absorcion", "absorción", "net absorption", "absorcion neta", "absorción neta"],
    "under_construction": ["under construction", "construccion", "construcción", "en construccion", "en construcción"],
    "vacancy_sf": ["vacancy sf", "vacancia sf", "espacio vacante", "vacante sf"],
}

QUERY_ENTITY_ALIASES = {
    "cuautitlan": "cuatitlan",
    "cuautitlán": "cuatitlan",
    "cdmx": "ciudad de mexico",
    "ciudad de mexico": "ciudad de mexico",
    "ciudad de méxico": "ciudad de mexico",
    "queretaro": "queretaro",
    "querétaro": "queretaro",
    "san luis potosi": "san luis potosi",
    "san luis potosí": "san luis potosi",
    "tepotzotlan": "tepotzotlan",
    "tepotzotlán": "tepotzotlan",
    "tultitlan": "tultitlan",
    "tultitlán": "tultitlan",
    "bajio": "bajio",
    "bajío": "bajio",
}

DISPLAY_ALIASES = {
    "Cuatitlán": "Cuautitlán",
}

GROUP_MARKET_REQUEST_PATTERNS = [
    "cada uno de sus submercados",
    "cada uno de los submercados",
    "por submercado",
    "sus submercados",
    "submercados"
]


def fix_mojibake(text):
    if not isinstance(text, str):
        return text
    try:
        if "Ã" in text or "Â" in text or "�" in text:
            return text.encode("latin1", errors="ignore").decode("utf-8", errors="ignore")
    except Exception:
        pass
    return text


def strip_accents(text):
    if text is None:
        return ""
    text = fix_mojibake(str(text))
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text


def normalize_text(text):
    text = strip_accents(text).lower().strip()
    text = re.sub(r"[^a-z0-9\s/%\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def canonicalize_query_entities(text):
    q = normalize_text(text)
    for src, dst in sorted(QUERY_ENTITY_ALIASES.items(), key=lambda x: len(normalize_text(x[0])), reverse=True):
        src_norm = normalize_text(src)
        dst_norm = normalize_text(dst)
        q = re.sub(rf"(?<!\w){re.escape(src_norm)}(?!\w)", dst_norm, q)
    return q


def display_name(name):
    if pd.isna(name):
        return name
    name = fix_mojibake(str(name))
    return DISPLAY_ALIASES.get(name, name)


def format_pct(x):
    return "N/D" if pd.isna(x) else f"{x * 100:.2f}%"


def format_num(x, decimals=0):
    return "N/D" if pd.isna(x) else f"{x:,.{decimals}f}"


def format_pp(x):
    return "N/D" if pd.isna(x) else f"{x * 100:+.2f} pp"


def contains_forbidden(query):
    q = canonicalize_query_entities(query)
    return any(normalize_text(p) in q for p in FORBIDDEN_PATTERNS)


@st.cache_data
def load_data():
    df = pd.read_csv(CSV_FILE, encoding="latin1")
    obj_cols = df.select_dtypes(include=["object"]).columns
    for col in obj_cols:
        df[col] = df[col].astype(str).map(fix_mojibake)

    numeric_cols = [
        "Asking price sf/yr", "Inventory %", "Inventory sf", "Net absorption",
        "Under construction", "Vacancy %", "Vacancy sf", "year", "quarter_num", "quarter_sort"
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["region_norm"] = df["region"].map(normalize_text)
    df["market_norm"] = df["market"].map(normalize_text)
    df["submarket_norm"] = df["submarket"].map(normalize_text)
    df["quarter_label"] = df["quarter"].astype(str).str.upper().str.replace(" ", "", regex=False)
    df["occupancy_pct"] = np.where(df["Vacancy %"].notna(), 1 - df["Vacancy %"], np.nan)
    df["market_display"] = df["market"].map(display_name)
    df["submarket_display"] = df["submarket"].map(display_name)

    market_map = (
        df[["market", "market_display", "market_norm"]]
        .dropna()
        .drop_duplicates()
        .sort_values("market_display")
    )
    submarket_map = (
        df[["submarket", "submarket_display", "submarket_norm", "market", "market_display", "market_norm"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["market_display", "submarket_display"])
    )
    return df, market_map, submarket_map


def detect_metric(query):
    q = canonicalize_query_entities(query)
    for metric, variants in METRIC_SYNONYMS.items():
        for variant in variants:
            if normalize_text(variant) in q:
                return metric
    if "ocup" in q:
        return "occupancy"
    if "vac" in q:
        return "vacancy"
    if "invent" in q:
        return "inventory_sf"
    return None


def detect_year_range(query, df):
    q = canonicalize_query_entities(query)
    years = sorted(df["year"].dropna().astype(int).unique().tolist())
    matches = re.findall(r"(20\d{2})", q)
    if len(matches) >= 2:
        y1, y2 = int(matches[0]), int(matches[1])
        return min(y1, y2), max(y1, y2)
    if len(matches) == 1:
        y = int(matches[0])
        return y, y
    if any(x in q for x in ["historico", "historica", "historico completo", "historia", "serie historica"]):
        return min(years), max(years)
    return None, None


def detect_quarter_token(query):
    raw = canonicalize_query_entities(query).replace(" ", "")
    m = re.search(r"([1-4]q20\d{2}|20\d{2}q[1-4])", raw)
    if not m:
        return None
    token = m.group(1).upper()
    if token.startswith("20"):
        year = token[:4]
        q = token[-1]
        return f"{q}Q{year}"
    return token


def is_yoy_request(query):
    q = canonicalize_query_entities(query)
    markers = [
        "yoy", "yoy ", " year over year", "ano contra ano", "año contra año",
        "crecimiento anual", "variacion anual", "variación anual",
        "cambio anual", "comparado con el ano anterior", "comparado con el año anterior"
    ]
    return any(normalize_text(m) in q for m in markers)


def is_average_request(query):
    q = canonicalize_query_entities(query)
    markers = [
        "promedio", "promedios", "average", "media", "mean", "promedio anual", "promedio historico"
    ]
    return any(normalize_text(m) in q for m in markers)


def explicit_entity_matches(query_norm, norm_list):
    found = []
    for norm in norm_list:
        if not norm:
            continue
        if re.search(rf"(?<!\w){re.escape(norm)}(?!\w)", query_norm):
            found.append(norm)
    return found


def fuzzy_candidates_from_query(query_norm, options):
    chunks = set()
    tokens = query_norm.split()
    for n in (1, 2, 3):
        for i in range(len(tokens) - n + 1):
            chunks.add(" ".join(tokens[i:i+n]))
    found = []
    for chunk in chunks:
        matches = get_close_matches(chunk, options, n=1, cutoff=0.86)
        if matches:
            found.extend(matches)
    return sorted(set(found))


def resolve_entities(query, market_map, submarket_map):
    qn = canonicalize_query_entities(query)

    market_norms = market_map["market_norm"].tolist()
    submarket_norms = submarket_map["submarket_norm"].tolist()

    found_sub_norms = explicit_entity_matches(qn, submarket_norms)
    found_market_norms = explicit_entity_matches(qn, market_norms)

    if not found_sub_norms:
        found_sub_norms = fuzzy_candidates_from_query(qn, submarket_norms)
    if not found_market_norms:
        found_market_norms = fuzzy_candidates_from_query(qn, market_norms)

    found_sub_norms = list(dict.fromkeys(found_sub_norms))
    found_market_norms = list(dict.fromkeys(found_market_norms))

    sub_df = submarket_map[submarket_map["submarket_norm"].isin(found_sub_norms)].copy()
    market_df = market_map[market_map["market_norm"].isin(found_market_norms)].copy()

    return qn, market_df, sub_df


def latest_quarter_value(df, value_col=None):
    if value_col is None:
        vals = df["quarter_sort"].dropna()
        return None if vals.empty else vals.max()
    tmp = df.dropna(subset=[value_col, "quarter_sort"])
    if tmp.empty:
        return None
    return tmp["quarter_sort"].max()


def metric_config(metric):
    if metric == "occupancy":
        return "occupancy_pct", "Ocupación", format_pct
    if metric == "vacancy":
        return "Vacancy %", "Vacancia", format_pct
    if metric == "asking_price":
        return "Asking price sf/yr", "Asking price sf/yr", lambda x: format_num(x, 2)
    if metric == "inventory_sf":
        return "Inventory sf", "Inventory sf", lambda x: format_num(x, 0)
    if metric == "net_absorption":
        return "Net absorption", "Net absorption", lambda x: format_num(x, 0)
    if metric == "under_construction":
        return "Under construction", "Under construction", lambda x: format_num(x, 0)
    if metric == "vacancy_sf":
        return "Vacancy sf", "Vacancy sf", lambda x: format_num(x, 0)
    return None, None, None


def build_series_table(data, metric, group_col):
    value_col, label, formatter = metric_config(metric)
    if value_col is None:
        return None, None, None
    display_group_col = "submarket_display" if group_col == "submarket" else "market_display"
    series = data[[display_group_col, "quarter_label", "quarter_sort", value_col]].copy()
    series = series.dropna(subset=[value_col]).sort_values([display_group_col, "quarter_sort"])
    if series.empty:
        return None, label, formatter
    series = series.rename(columns={display_group_col: "entity", value_col: label})
    series["display"] = series[label].map(formatter)
    return series, label, formatter


def render_series_answer(data, metric, group_col, title_text):
    series, label, _formatter = build_series_table(data, metric, group_col)
    if series is None or series.empty:
        st.warning("No encontré datos para esa combinación de filtros.")
        return

    st.subheader(f"{label} - {title_text}")
    pivot = series.pivot(index="quarter_label", columns="entity", values=label)
    order_df = (
        series[["quarter_label", "quarter_sort"]]
        .drop_duplicates()
        .sort_values("quarter_sort")
    )
    pivot = pivot.reindex(order_df["quarter_label"].tolist())
    st.line_chart(pivot)

    show = series.rename(columns={"entity": "Entidad", "quarter_label": "Quarter", "display": "Valor"})[
        ["Entidad", "Quarter", "Valor"]
    ]
    st.dataframe(show, use_container_width=True, hide_index=True)

    if metric == "occupancy":
        st.success("La ocupación está calculada como 1 - vacancia.")
    else:
        st.success("Aquí tienes la serie histórica solicitada.")


def render_single_quarter_answer(data, metric, group_col, quarter_label, title_text):
    series, label, _formatter = build_series_table(data, metric, group_col)
    if series is None or series.empty:
        st.warning("No encontré datos para esa combinación de filtros.")
        return True
    single = series[series["quarter_label"].str.upper() == quarter_label.upper()].copy()
    if single.empty:
        st.warning(f"No encontré datos para {quarter_label}.")
        return True
    st.subheader(f"{label} - {title_text} - {quarter_label.upper()}")
    show = single.rename(columns={"entity": "Entidad", "quarter_label": "Quarter", "display": "Valor"})[
        ["Entidad", "Quarter", "Valor"]
    ]
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.success("Aquí tienes el dato solicitado.")
    return True


def build_inventory_share_breakdown(data):
    latest_q = latest_quarter_value(data, "Inventory sf")
    if latest_q is None:
        return None, None, None
    latest = data[(data["quarter_sort"] == latest_q) & (data["Inventory sf"].notna())].copy()
    if latest.empty:
        return None, None, None
    total_inventory = latest["Inventory sf"].sum()
    breakdown = (
        latest.groupby("submarket_display", as_index=False)["Inventory sf"].sum()
        .sort_values("Inventory sf", ascending=False)
    )
    breakdown["Participación"] = breakdown["Inventory sf"] / total_inventory
    quarter_label = latest["quarter_label"].iloc[0]
    return total_inventory, breakdown, quarter_label


def render_inventory_share_point(market_display, data):
    total_inventory, breakdown, quarter_label = build_inventory_share_breakdown(data)
    if total_inventory is None:
        st.warning("No encontré inventario para ese mercado.")
        return True

    st.subheader(f"Inventario de {market_display} - {quarter_label}")
    st.write(f"Inventario sf total: **{format_num(total_inventory, 0)}**")

    show = breakdown.copy()
    show["Inventory sf"] = show["Inventory sf"].map(lambda x: format_num(x, 0))
    show["Participación"] = breakdown["Participación"].map(format_pct)
    show = show.rename(columns={"submarket_display": "Submercado"})[["Submercado", "Inventory sf", "Participación"]]
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.success(f"El inventario sf total de {market_display} en {quarter_label} es {format_num(total_inventory, 0)}.")
    return True


def render_inventory_share_series(market_display, data):
    tmp = data.dropna(subset=["Inventory sf", "quarter_sort"]).copy()
    if tmp.empty:
        st.warning("No encontré inventario para ese mercado en ese periodo.")
        return True

    grouped = (
        tmp.groupby(["quarter_label", "quarter_sort", "submarket_display"], as_index=False)["Inventory sf"].sum()
        .sort_values(["quarter_sort", "submarket_display"])
    )
    totals = grouped.groupby("quarter_label", as_index=False)["Inventory sf"].sum().rename(columns={"Inventory sf": "Total Inventory sf"})
    grouped["Participación"] = grouped.groupby("quarter_label")["Inventory sf"].transform(lambda s: s / s.sum())

    pivot = grouped.pivot(index="quarter_label", columns="submarket_display", values="Participación")
    order_df = grouped[["quarter_label", "quarter_sort"]].drop_duplicates().sort_values("quarter_sort")
    pivot = pivot.reindex(order_df["quarter_label"].tolist())

    st.subheader(f"Participación de submercados en {market_display} - Serie histórica")
    st.line_chart(pivot)

    show = grouped.merge(totals, on="quarter_label", how="left").copy()
    show["Inventory sf"] = show["Inventory sf"].map(lambda x: format_num(x, 0))
    show["Total Inventory sf"] = show["Total Inventory sf"].map(lambda x: format_num(x, 0))
    show["Participación"] = grouped["Participación"].map(format_pct)
    show = show.rename(columns={
        "quarter_label": "Quarter",
        "submarket_display": "Submercado"
    })[["Quarter", "Submercado", "Inventory sf", "Total Inventory sf", "Participación"]]
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.success("Aquí tienes la evolución de la participación por submercado en el periodo solicitado.")
    return True


def handle_inventory_share(query_norm, full_df, market_df, y1=None, y2=None):
    wants_total = "invent" in query_norm and "total" in query_norm
    wants_share = any(p in query_norm for p in [normalize_text(x) for x in GROUP_MARKET_REQUEST_PATTERNS]) or \
                  any(p in query_norm for p in ["representa", "participacion", "share", "porcentaje", "mix"])

    if market_df.empty or not (wants_total or wants_share):
        return False

    market_display = market_df.iloc[0]["market_display"]
    market_norm = market_df.iloc[0]["market_norm"]

    sub = full_df[full_df["market_norm"] == market_norm].copy()

    if y1 is not None and y2 is not None:
        sub = sub[(sub["year"] >= y1) & (sub["year"] <= y2)].copy()

    if sub.empty:
        st.warning("No encontré inventario para ese mercado en ese periodo.")
        return True

    if wants_share and y1 is not None and y2 is not None:
        return render_inventory_share_series(market_display, sub)

    return render_inventory_share_point(market_display, sub)


def handle_rankings(query_norm, data, metric):
    if not any(word in query_norm for word in ["top", "mayor", "menor"]):
        return False

    value_col, label, formatter = metric_config(metric)
    if value_col is None:
        st.warning("No pude construir el ranking con esa métrica.")
        return True

    latest_q = latest_quarter_value(data, value_col)
    if latest_q is None:
        st.warning("No encontré datos para construir el ranking.")
        return True

    latest = data[(data["quarter_sort"] == latest_q) & (data[value_col].notna())].copy()
    if latest.empty:
        st.warning("No encontré datos para construir el ranking.")
        return True

    use_submarket = any(x in query_norm for x in ["submercado", "submarket"])
    group_col = "submarket_display" if use_submarket else "market_display"

    top_n = 5
    m = re.search(r"top\s+(\d+)", query_norm)
    if m:
        top_n = int(m.group(1))

    ascending = "menor" in query_norm and "mayor" not in query_norm
    tbl = latest.groupby(group_col, as_index=False)[value_col].mean().sort_values(value_col, ascending=ascending).head(top_n)

    show = tbl.copy()
    show[label] = show[value_col].map(formatter)
    show = show.rename(columns={group_col: "Entidad"})[["Entidad", label]]

    st.subheader(f"Top {top_n} por {label} - {latest['quarter_label'].iloc[0]}")
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.success("Aquí tienes el ranking más reciente.")
    return True


def build_yoy_table(data, metric, group_col):
    value_col, label, formatter = metric_config(metric)
    if value_col is None:
        return None, None

    display_group_col = "submarket_display" if group_col == "submarket" else "market_display"
    tmp = data[[display_group_col, "quarter_label", "quarter_sort", "year", "quarter_num", value_col]].dropna(subset=[value_col]).copy()
    if tmp.empty:
        return None, label

    tmp = tmp.rename(columns={display_group_col: "Entidad", value_col: "current_value"})
    prev = tmp[["Entidad", "year", "quarter_num", "current_value"]].copy()
    prev["year"] = prev["year"] + 1
    prev = prev.rename(columns={"current_value": "prev_year_value"})
    merged = tmp.merge(prev, on=["Entidad", "year", "quarter_num"], how="left")
    merged["YoY %"] = np.where(
        merged["prev_year_value"].notna() & (merged["prev_year_value"] != 0),
        (merged["current_value"] - merged["prev_year_value"]) / merged["prev_year_value"],
        np.nan
    )
    merged["YoY delta"] = merged["current_value"] - merged["prev_year_value"]
    merged["Quarter"] = merged["quarter_label"]
    merged["Valor actual"] = merged["current_value"].map(formatter)
    merged["Valor año previo"] = merged["prev_year_value"].map(formatter)
    if metric in ["vacancy", "occupancy"]:
        merged["Cambio YoY"] = merged["YoY delta"].map(format_pp)
    else:
        merged["Cambio YoY"] = merged["YoY %"].map(format_pct)
        merged["Cambio absoluto"] = merged["YoY delta"].map(lambda x: format_num(x, 2 if metric == "asking_price" else 0))
    return merged, label


def render_yoy_answer(data, metric, group_col, title_text):
    yoy, label = build_yoy_table(data, metric, group_col)
    if yoy is None or yoy.empty:
        st.warning("No encontré datos suficientes para calcular YoY.")
        return True

    yoy = yoy.dropna(subset=["prev_year_value"]).copy()
    if yoy.empty:
        st.warning("No hay suficientes datos con año previo comparable para calcular YoY.")
        return True

    st.subheader(f"{label} - YoY - {title_text}")

    if metric in ["vacancy", "occupancy"]:
        chart_col = "YoY delta"
        chart_title = "Cambio YoY (pp)"
    else:
        chart_col = "YoY %"
        chart_title = "Cambio YoY (%)"

    pivot = yoy.pivot(index="Quarter", columns="Entidad", values=chart_col)
    order_df = yoy[["Quarter", "quarter_sort"]].drop_duplicates().sort_values("quarter_sort")
    pivot = pivot.reindex(order_df["Quarter"].tolist())
    st.line_chart(pivot)

    cols = ["Entidad", "Quarter", "Valor actual", "Valor año previo", "Cambio YoY"]
    if metric not in ["vacancy", "occupancy"]:
        cols.append("Cambio absoluto")
    show = yoy[cols].copy()
    st.dataframe(show, use_container_width=True, hide_index=True)
    st.success("Aquí tienes el análisis YoY.")
    return True


def render_average_answer(data, metric, group_col, title_text, y1=None, y2=None):
    value_col, label, formatter = metric_config(metric)
    if value_col is None:
        st.warning("No pude calcular el promedio con esa métrica.")
        return True

    display_group_col = "submarket_display" if group_col == "submarket" else "market_display"
    tmp = data[[display_group_col, value_col]].dropna(subset=[value_col]).copy()
    if tmp.empty:
        st.warning("No encontré datos suficientes para calcular promedios.")
        return True

    avg = tmp.groupby(display_group_col, as_index=False)[value_col].mean().sort_values(value_col, ascending=False)
    avg["Promedio"] = avg[value_col].map(formatter)
    show = avg.rename(columns={display_group_col: "Entidad"})[["Entidad", "Promedio"]]

    title_suffix = ""
    if y1 is not None and y2 is not None:
        title_suffix = f" ({y1}-{y2})" if y1 != y2 else f" ({y1})"

    st.subheader(f"Promedio de {label} - {title_text}{title_suffix}")
    st.dataframe(show, use_container_width=True, hide_index=True)

    if len(show) == 1:
        st.success(f"El promedio de {label} para {title_text}{title_suffix} es {show['Promedio'].iloc[0]}.")
    else:
        st.success("Aquí tienes los promedios solicitados.")
    return True


def main():
    st.title("Agente de mercado | Bajío + Centro")
    st.markdown("""
    Este agente responde preguntas de mercado industrial en Bajío y Centro.

    **Ejemplos:**
    - Vacancia de Naucalpan de 2020 a 2025  
    - Inventario total de Ciudad de México  
    - Participación por submercado  
    - YoY de renta  
    """)
    st.caption("Cobertura actual: Bajío y Centro. Norte aún no está habilitado.")

    df, market_map, submarket_map = load_data()

    query = st.text_input(
        "Haz una pregunta de mercado:",
        placeholder="Ejemplo: participación de submercados en Ciudad de México de 2020 a 2025"
    )

    if not query:
        with st.expander("Ejemplos de preguntas"):
            st.markdown("""
            - vacancia de Naucalpan de 2020 a 2025  
            - dime la ocupación de Cuautitlán y Tlalnepantla desde 2020 hasta 2025  
            - cuál es el inventario sf total de Ciudad de México y cuánto representa cada uno de sus submercados  
            - participación de submercados en Ciudad de México de 2020 a 2025  
            - crecimiento YoY de la vacancia en Naucalpan en 2024  
            - promedio de vacancia de Naucalpan de 2020 a 2025  
            - YoY de renta en Querétaro  
            - top 5 submercados con mayor vacancia en Centro  
            """)
        return

    if contains_forbidden(query):
        st.warning("Puedo compartir la conclusión y el dato procesado, pero no la fuente, la traza interna ni el material base.")
        return

    qn, matched_markets, matched_submarkets = resolve_entities(query, market_map, submarket_map)

    if "norte" in qn:
        st.info("La región Norte aún no está habilitada.")
        return

    y1, y2 = detect_year_range(query, df)

    if handle_inventory_share(qn, df, matched_markets, y1, y2):
        return

    metric = detect_metric(query)
    if metric is None:
        st.warning("No pude identificar la métrica. Prueba con vacancia, ocupación, inventario, renta, absorción o under construction.")
        return

    data = df.copy()
    if y1 is not None and y2 is not None:
        data = data[(data["year"] >= y1) & (data["year"] <= y2)]

    if not matched_submarkets.empty:
        norms = matched_submarkets["submarket_norm"].dropna().unique().tolist()
        data = data[data["submarket_norm"].isin(norms)].copy()
        group_col = "submarket"
        entity_label = ", ".join(matched_submarkets["submarket_display"].drop_duplicates().tolist())
    elif not matched_markets.empty:
        norms = matched_markets["market_norm"].dropna().unique().tolist()
        data = data[data["market_norm"].isin(norms)].copy()
        group_col = "market"
        entity_label = ", ".join(matched_markets["market_display"].drop_duplicates().tolist())
    else:
        st.warning("No pude identificar el mercado o submercado. Intenta con nombres como Naucalpan, Cuautitlán, Tlalnepantla, Querétaro o Ciudad de México.")
        return

    if data.empty:
        st.warning("No encontré datos con esos filtros.")
        return

    if is_yoy_request(query):
        render_yoy_answer(data, metric, group_col, entity_label)
        return

    if is_average_request(query):
        render_average_answer(data, metric, group_col, entity_label, y1, y2)
        return

    if handle_rankings(qn, data, metric):
        return

    quarter_token = detect_quarter_token(query)
    if quarter_token:
        if render_single_quarter_answer(data, metric, group_col, quarter_token, entity_label):
            return

    render_series_answer(data, metric, group_col, entity_label)


if __name__ == "__main__":
    main()
