import io
import time
import numpy as np
import pandas as pd
import streamlit as st

# ---------------- Page setup ----------------
st.set_page_config(
    page_title="Remote Sensing Index Calculator",
    page_icon="🌿",
    layout="centered"
)

# ---------------- Minimal styling ----------------
st.markdown("""
<style>
h1, h2, h3 { color:#0a0a0a; margin-bottom:0.4rem; }
.block-container { padding-top: 1.1rem; }
.stButton > button {
    background:#16A34A; color:white; border-radius:10px; border:1px solid #16A34A;
    padding:0.45rem 0.9rem; font-weight:600;
}
.stButton > button:hover { filter:brightness(0.95); }
.footer {
    margin-top: 2rem; padding: 0.8rem 0; text-align:center; color:#111;
    border-top:1px solid #e7e7e7;
}
.footer a { color:#16A34A; text-decoration:none; font-weight:600; }
.footer a:hover { text-decoration:underline; }
</style>
""", unsafe_allow_html=True)

# ---------------- Utilities ----------------
def safe_div(num, den):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(den) < 1e-12, np.nan, num / den)

# Index calculators
def calc_ndvi(nir, red):      return safe_div(nir - red, nir + red)
def calc_evi(nir, red, blue, G=2.5, C1=6.0, C2=7.5, L=1.0):
    return G * safe_div(nir - red, nir + C1*red - C2*blue + L)
def calc_ndwi(green, nir):    return safe_div(green - nir, green + nir)
def calc_ndmi(nir, swir1):    return safe_div(nir - swir1, nir + swir1)
def calc_savi(nir, red, L=0.5): return (1 + L) * safe_div(nir - red, nir + red + L)
def calc_gndvi(nir, green):   return safe_div(nir - green, nir + green)
def calc_arvi(nir, red, blue):
    rb = (2*red - blue)
    return safe_div(nir - rb, nir + rb)
def calc_bai(red, nir):       return 1.0 / (((red - 0.05)**2) + ((nir - 0.2)**2))
def calc_ndbi(swir1, nir):    return safe_div(swir1 - nir, swir1 + nir)
def calc_msavi(nir, red):
    return (2*nir + 1 - np.sqrt((2*nir + 1)**2 - 8*(nir - red))) / 2

# Descriptions + inputs + ranges + LaTeX
INDEX_DEFS = {
    "NDVI (Normalized Difference Vegetation Index)": {
        "func": calc_ndvi,
        "inputs": ["NIR", "Red"],
        "range": "[-1, 1]",
        "desc": "Vegetation greenness and vigor; robust, widely used.",
        "latex": r"\mathrm{NDVI}=\frac{NIR-Red}{NIR+Red}"
    },
    "EVI (Enhanced Vegetation Index)": {
        "func": calc_evi,
        "inputs": ["NIR", "Red", "Blue"],
        "range": "≈ [-1, 1] (varies)",
        "desc": "Improves sensitivity in high biomass regions; reduces atmospheric and canopy background effects.",
        "latex": r"\mathrm{EVI}=G\cdot\frac{NIR-Red}{NIR+C_1\cdot Red - C_2\cdot Blue + L},\ G=2.5, C_1=6, C_2=7.5, L=1",
        "advanced": ["G", "C1", "C2", "L"]
    },
    "NDWI (Normalized Difference Water Index)": {
        "func": calc_ndwi,
        "inputs": ["Green", "NIR"],
        "range": "[-1, 1]",
        "desc": "Open water detection; positive values often indicate water.",
        "latex": r"\mathrm{NDWI}=\frac{Green-NIR}{Green+NIR}"
    },
    "NDMI (Normalized Difference Moisture Index)": {
        "func": calc_ndmi,
        "inputs": ["NIR", "SWIR1"],
        "range": "[-1, 1]",
        "desc": "Vegetation/canopy moisture; useful for drought monitoring.",
        "latex": r"\mathrm{NDMI}=\frac{NIR-SWIR1}{NIR+SWIR1}"
    },
    "SAVI (Soil Adjusted Vegetation Index)": {
        "func": calc_savi,
        "inputs": ["NIR", "Red"],
        "range": "[-1, 1]",
        "desc": "Vegetation index minimizing soil brightness influence; good for sparse canopies.",
        "latex": r"\mathrm{SAVI}=(1+L)\cdot\frac{NIR-Red}{NIR+Red+L},\ L=0.5",
        "advanced": ["L"]
    },
    "GNDVI (Green NDVI)": {
        "func": calc_gndvi,
        "inputs": ["NIR", "Green"],
        "range": "[-1, 1]",
        "desc": "Chlorophyll content proxy; sensitive to mid-late season stress.",
        "latex": r"\mathrm{GNDVI}=\frac{NIR-Green}{NIR+Green}"
    },
    "ARVI (Atmospherically Resistant VI)": {
        "func": calc_arvi,
        "inputs": ["NIR", "Red", "Blue"],
        "range": "[-1, 1]",
        "desc": "Reduces aerosol effects using a blue-corrected red term.",
        "latex": r"\mathrm{ARVI}=\frac{NIR-(2\cdot Red-Blue)}{NIR+(2\cdot Red-Blue)}"
    },
    "BAI (Burned Area Index)": {
        "func": calc_bai,
        "inputs": ["Red", "NIR"],
        "range": "unbounded positive",
        "desc": "Highlights burned surfaces; larger values indicate higher burn likelihood.",
        "latex": r"\mathrm{BAI}=\frac{1}{(Red-0.05)^2+(NIR-0.2)^2}"
    },
    "NDBI (Normalized Difference Built-up Index)": {
        "func": calc_ndbi,
        "inputs": ["SWIR1", "NIR"],
        "range": "[-1, 1]",
        "desc": "Built-up/urban detection; positive often indicates built-up.",
        "latex": r"\mathrm{NDBI}=\frac{SWIR1-NIR}{SWIR1+NIR}"
    },
    "MSAVI (Modified SAVI)": {
        "func": calc_msavi,
        "inputs": ["NIR", "Red"],
        "range": "[-1, 1]",
        "desc": "Vegetation detection with minimal soil influence (no L parameter needed).",
        "latex": r"\mathrm{MSAVI}=\frac{2\cdot NIR+1-\sqrt{(2\cdot NIR+1)^2-8\cdot(NIR-Red)}}{2}"
    },
}

# Session state
if "last_result" not in st.session_state: st.session_state.last_result = None
if "last_choice" not in st.session_state: st.session_state.last_choice = None
if "history" not in st.session_state: st.session_state.history = []

# ---------------- UI ----------------
st.title("Remote Sensing Index Calculator")

top_l, top_r = st.columns([1,1])
with top_l:
    choice = st.selectbox("Choose a calculation", list(INDEX_DEFS.keys()), index=0)
with top_r:
    scale_mode = st.radio("Input scale", ["Reflectance 0–1", "Scaled 0–10000"], index=0, horizontal=True)

decimals = st.slider("Decimal places", 0, 6, 3)

# Inputs
req = INDEX_DEFS[choice]["inputs"]
st.subheader("Inputs")
cols = st.columns(len(req))
values = {}
for i, band in enumerate(req):
    with cols[i]:
        values[band] = st.number_input(
            band,
            min_value=0.0,
            max_value=10000.0 if scale_mode.endswith("10000") else 1.0,
            value=0.3 if (band not in ["SWIR1", "Blue"]) else (0.2 if band=="SWIR1" else 0.15),
            step=0.001, format="%.6f"
        )

# Advanced params
adv_vals = {}
if "advanced" in INDEX_DEFS[choice]:
    with st.expander("Advanced parameters", expanded=False):
        if choice.startswith("EVI"):
            G  = st.number_input("G",  value=2.5, step=0.1)
            C1 = st.number_input("C1", value=6.0, step=0.1)
            C2 = st.number_input("C2", value=7.5, step=0.1)
            L  = st.number_input("L",  value=1.0, step=0.1)
            adv_vals = {"G": G, "C1": C1, "C2": C2, "L": L}
        if choice.startswith("SAVI"):
            L = st.number_input("L", value=0.5, step=0.1)
            adv_vals = {"L": L}

# ---- Transparent description + formula (directly below inputs) ----
st.markdown("**About this index**")
st.write(INDEX_DEFS[choice]["desc"])
st.caption(f"Expected range: {INDEX_DEFS[choice]['range']}")
st.latex(INDEX_DEFS[choice]["latex"])

# Buttons
b1, b2, _ = st.columns([1,1,3])
compute_clicked = b1.button("Compute")
clear_clicked   = b2.button("Clear result")

if clear_clicked:
    st.session_state.last_result = None
    st.session_state.last_choice = None

# Compute single
if compute_clicked:
    vec = {k: (v/10000.0 if scale_mode.endswith("10000") else v) for k, v in values.items()}
    func = INDEX_DEFS[choice]["func"]
    try:
        if choice.startswith("EVI"):
            res = func(vec["NIR"], vec["Red"], vec["Blue"], **adv_vals)
        elif choice.startswith("SAVI"):
            res = func(vec["NIR"], vec["Red"], **adv_vals)
        else:
            args = [vec[c] for c in req]
            res = func(*args)

        result_value = None if np.isnan(res) else float(res)
        if result_value is not None:
            result_value = round(result_value, decimals)

        st.session_state.last_result = result_value
        st.session_state.last_choice = choice

        st.session_state.history.append({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "index": choice,
            **{k: round(v, 6) for k, v in vec.items()},
            **adv_vals,
            "result": result_value
        })
    except Exception as e:
        st.error(f"Error computing {choice}: {e}")

# Result (sticky)
if st.session_state.last_result is not None:
    st.success(f"**{st.session_state.last_choice} = {st.session_state.last_result}** · "
               f"Range: {INDEX_DEFS[st.session_state.last_choice]['range']}")
elif st.session_state.last_choice:
    st.warning("Result is NaN (likely division by zero). Check inputs.")

# ---------------- Batch CSV ----------------
st.subheader("Batch CSV")
st.caption(
    "Upload a CSV with the columns required by the **selected index**. "
    "Headers expected: " + ", ".join(req)
)

# Sample template
sample_df = pd.DataFrame([{k: 0.3 for k in req}])
st.download_button(
    "Download sample CSV",
    data=sample_df.to_csv(index=False),
    file_name="sample_template.csv",
    mime="text/csv"
)

uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        missing = [c for c in req if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            df_in = df.copy()
            if scale_mode.endswith("10000"):
                for c in req: df_in[c] = df_in[c] / 10000.0

            if choice.startswith("EVI"):
                df_in[choice] = calc_evi(
                    df_in["NIR"], df_in["Red"], df_in["Blue"],
                    **({"G":2.5,"C1":6.0,"C2":7.5,"L":1.0} | adv_vals)
                )
            elif choice.startswith("SAVI"):
                df_in[choice] = calc_savi(df_in["NIR"], df_in["Red"], **adv_vals)
            else:
                func = INDEX_DEFS[choice]["func"]
                args = [df_in[c] for c in req]
                df_in[choice] = func(*args)

            df_out = df.copy()
            df_out[choice] = np.round(df_in[choice].astype(float), decimals)
            st.dataframe(df_out.head(20), use_container_width=True)
            st.download_button(
                "Download results CSV",
                data=df_out.to_csv(index=False),
                file_name=f"{choice.split('(')[0].strip()}_results.csv",
                mime="text/csv"
            )
    except Exception as e:
        st.error(f"CSV processing error: {e}")

# ---------------- Help ----------------
with st.expander("Band mapping tips"):
    st.markdown("""
**Sentinel-2:** NIR=B8, Red=B4, Green=B3, Blue=B2, SWIR1=B11, SWIR2=B12  
**Landsat 8/9:** NIR=B5, Red=B4, Green=B3, Blue=B2, SWIR1=B6, SWIR2=B7  

Use surface reflectance in **0–1** where possible. If your inputs are scaled **0–10000**, select that mode—the app converts.
""")

# ---------------- Footer ----------------
st.markdown(
    """
    <div class="footer">
        Made by <b>Surabhi</b> · 
        <a href="https://github.com/Surabhi3011" target="_blank">GitHub</a> · 
        <a href="https://geocloudinsights.substack.com/" target="_blank">Blog</a> · 
        <a href="https://www.linkedin.com/in/surabhiguptageo/" target="_blank">LinkedIn</a>
    </div>
    """,
    unsafe_allow_html=True
)
