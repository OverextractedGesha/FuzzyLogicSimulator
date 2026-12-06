"""Interactive Streamlit GUI for the from-scratch Mamdani Fuzzy Logic AC Controller."""

from __future__ import annotations

import streamlit as st

from fuzzy_ac import (
    HUMIDITY_TERMS,
    RULE_BASE,
    TEMP_TERMS,
    InferenceResult,
    evaluate_flc,
)
from plotting import (
    figure_to_png_bytes,
    plot_defuzzification,
    plot_mamdani_inference,
    plot_membership_functions,
)

st.set_page_config(
    page_title="AC Fan Speed — Mamdani Fuzzy Logic Controller",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Explicit session state initialization
if "temp_input" not in st.session_state:
    st.session_state["temp_input"] = 32.9
if "humidity_input" not in st.session_state:
    st.session_state["humidity_input"] = 64.0


def set_preset(temp_val: float, humidity_val: float) -> None:
    st.session_state["temp_input"] = temp_val
    st.session_state["humidity_input"] = humidity_val


@st.cache_data(max_entries=128)
def run_fuzzy_cached(temp: float, humidity: float) -> InferenceResult:
    return evaluate_flc(temp=temp, humidity=humidity)


@st.cache_data(max_entries=64)
def render_membership_png(temp: float, humidity: float) -> bytes:
    res = run_fuzzy_cached(temp, humidity)
    return figure_to_png_bytes(plot_membership_functions(res))


@st.cache_data(max_entries=64)
def render_inference_png(temp: float, humidity: float) -> bytes:
    res = run_fuzzy_cached(temp, humidity)
    return figure_to_png_bytes(plot_mamdani_inference(res))


@st.cache_data(max_entries=64)
def render_defuzz_png(temp: float, humidity: float) -> bytes:
    res = run_fuzzy_cached(temp, humidity)
    return figure_to_png_bytes(plot_defuzzification(res))


# Sidebar controls
with st.sidebar:
    st.header("Controller inputs")
    st.caption("From-scratch Mamdani max-min inference with centroid defuzzification.")

    temp = st.slider(
        "Room temperature (°C)",
        min_value=0.0,
        max_value=50.0,
        step=0.1,
        key="temp_input",
    )
    humidity = st.slider(
        "Room humidity (%)",
        min_value=0.0,
        max_value=100.0,
        step=0.5,
        key="humidity_input",
    )

    st.divider()
    st.subheader("Quick presets")
    st.button(
        "Default (32.9°C, 64%)",
        key="preset_default",
        on_click=set_preset,
        args=(32.9, 64.0),
        width="stretch",
    )
    st.button(
        "Cool and dry (12.0°C, 25%)",
        key="preset_cool",
        on_click=set_preset,
        args=(12.0, 25.0),
        width="stretch",
    )
    st.button(
        "Hot and humid (42.0°C, 85%)",
        key="preset_hot",
        on_click=set_preset,
        args=(42.0, 85.0),
        width="stretch",
    )

result = run_fuzzy_cached(temp, humidity)
dominant_term, dominant_alpha = result.dominant_term

# Main header
st.title("AC fan speed fuzzy logic controller")

# Top KPI cards
kpi_cols = st.columns(4)
with kpi_cols[0]:
    with st.container(border=True):
        st.metric(
            label="Defuzzified fan speed (z*)",
            value=f"{result.fan_speed:.4f}",
            delta="Range 0.0 – 3.0",
            delta_color="off",
        )
with kpi_cols[1]:
    with st.container(border=True):
        st.metric(
            label="Dominant output set",
            value=dominant_term,
            delta=f"α = {dominant_alpha:.4f}",
            delta_color="off",
        )
with kpi_cols[2]:
    with st.container(border=True):
        st.metric(
            label="Active fuzzy rules",
            value=f"{len(result.active_rules)} / {len(result.rules)}",
            delta="Mamdani MIN > 0",
            delta_color="off",
        )
with kpi_cols[3]:
    with st.container(border=True):
        st.metric(
            label="Current inputs",
            value=f"{result.temp:.1f} °C",
            delta=f"Humidity {result.humidity:.1f}%",
            delta_color="off",
        )

st.divider()

# View selector (renders only the active section for fast reruns)
view = st.segmented_control(
    "Inspection view",
    options=[
        "Membership functions",
        "Mamdani inference",
        "Defuzzification",
        "Rule matrix",
    ],
    default="Membership functions",
    selection_mode="single",
    key="active_view",
)

if view == "Membership functions":
    png_bytes = render_membership_png(temp, humidity)
    st.image(
        png_bytes,
        width="stretch",
        alt="Input membership functions for temperature and humidity with crisp input markers, and output membership function for fan speed",
    )

    col_t, col_h, col_o = st.columns(3)
    with col_t:
        st.subheader("Temperature IMF degrees")
        st.table(
            [{"Term": k, "μ value": f"{v:.4f}"} for k, v in result.temp_mf.items()],
            alt="Fuzzified membership degrees for temperature",
        )
    with col_h:
        st.subheader("Humidity IMF degrees")
        st.table(
            [{"Term": k, "μ value": f"{v:.4f}"} for k, v in result.humidity_mf.items()],
            alt="Fuzzified membership degrees for humidity",
        )
    with col_o:
        st.subheader("Aggregated OMF levels")
        st.table(
            [{"Term": k, "Clipped α": f"{v:.4f}"} for k, v in result.aggregated_levels.items()],
            alt="Aggregated maximum firing strengths for fan speed output sets",
        )

    st.download_button(
        "Download membership functions PNG",
        data=png_bytes,
        file_name="membership_functions.png",
        mime="image/png",
        icon=":material/download:",
        key="dl_mf",
    )

elif view == "Mamdani inference":
    png_bytes = render_inference_png(temp, humidity)
    st.image(
        png_bytes,
        width="stretch",
        alt="Graphical Mamdani max-min inference diagram showing each active rule and the aggregated centroid output",
    )

    st.subheader("All 9 fuzzy rule evaluations")
    rule_rows = [
        {
            "Rule": r.rule_id,
            "Status": "Active" if r.firing_strength > 0.0 else "Inactive",
            "Temperature": f"{r.temp_term} ({r.temp_degree:.4f})",
            "Humidity": f"{r.humidity_term} ({r.humidity_degree:.4f})",
            "Consequent": r.output_term,
            "Firing strength (α = min)": f"{r.firing_strength:.4f}",
        }
        for r in result.rules
    ]
    st.dataframe(
        rule_rows,
        hide_index=True,
        width="stretch",
        alt="Evaluation table of all nine Mamdani fuzzy rules",
    )

    st.download_button(
        "Download Mamdani inference PNG",
        data=png_bytes,
        file_name="mamdani_inference.png",
        mime="image/png",
        icon=":material/download:",
        key="dl_inf",
    )

elif view == "Defuzzification":
    png_bytes = render_defuzz_png(temp, humidity)
    st.image(
        png_bytes,
        width="stretch",
        alt="Zoomed aggregated output membership function showing shaded max envelope and centroid vertical line",
    )

    st.subheader("Centroid integral calculation")
    st.latex(r"z^* = \frac{\int_{0}^{3} z \cdot \mu_{\text{agg}}(z)\,dz}{\int_{0}^{3} \mu_{\text{agg}}(z)\,dz}")

    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.metric("Numerator ∫ z·μ(z) dz", f"{result.first_moment:.6f}")
    with c2:
        with st.container(border=True):
            st.metric("Denominator ∫ μ(z) dz", f"{result.area:.6f}")
    with c3:
        with st.container(border=True):
            st.metric("Centroid fan speed z*", f"{result.fan_speed:.6f}")

    st.download_button(
        "Download defuzzification PNG",
        data=png_bytes,
        file_name="defuzzification.png",
        mime="image/png",
        icon=":material/download:",
        key="dl_defuzz",
    )

elif view == "Rule matrix":
    st.subheader("Fuzzy rule base (Figure 3)")
    active_map = {(r.temp_term, r.humidity_term): r.firing_strength for r in result.rules}
    rule_lookup = {(t, h): out for _, t, h, out in RULE_BASE}

    matrix_rows = []
    for t_term in TEMP_TERMS:
        row: dict[str, str] = {"Temperature": t_term}
        for h_term in HUMIDITY_TERMS:
            out_term = rule_lookup[(t_term, h_term)]
            alpha = active_map[(t_term, h_term)]
            row[h_term] = f"{out_term} (α={alpha:.2f})" if alpha > 0.0 else out_term
        matrix_rows.append(row)

    st.table(
        matrix_rows,
        alt="Three by three fuzzy rule matrix mapping temperature and humidity to fan speed",
    )
