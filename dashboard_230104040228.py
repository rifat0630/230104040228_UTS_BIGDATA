import os
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.linear_model import LinearRegression


st.set_page_config(
    page_title="UTS Big Data Analysis",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    .stApp {
        background-color: #f6f8fb;
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        padding-left: 2.2rem;
        padding-right: 2.2rem;
    }

    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%);
        padding: 28px 32px;
        border-radius: 20px;
        color: white;
        margin-bottom: 1.3rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.20);
    }

    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }

    .hero-subtitle {
        font-size: 0.95rem;
        opacity: 0.92;
        line-height: 1.6;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }

    .card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 18px;
        padding: 18px 20px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
    }

    .metric-label {
        font-size: 0.92rem;
        color: #64748b;
        margin-bottom: 0.4rem;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #0f172a;
    }

    .metric-note {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-top: 0.35rem;
    }

    .insight-box {
        background: #ecfeff;
        border-left: 6px solid #06b6d4;
        padding: 18px;
        border-radius: 14px;
        color: #164e63;
        margin-top: 0.8rem;
        margin-bottom: 0.8rem;
    }

    .footer-box {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 16px 20px;
        color: #475569;
        font-size: 0.92rem;
        margin-top: 1rem;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #edf2f7;
        border-radius: 10px 10px 0 0;
        padding: 10px 18px;
    }

    .stTabs [aria-selected="true"] {
        background-color: #dbeafe !important;
        color: #1d4ed8 !important;
        font-weight: 700;
    }

    section[data-testid="stSidebar"] {
        background-color: #eef2f7;
        border-right: 1px solid #dbe3ee;
    }

    .sidebar-box {
        background: white;
        padding: 14px;
        border-radius: 14px;
        border: 1px solid #e5e7eb;
        margin-top: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOAD DATA
# ============================================================
@st.cache_data
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    energy_total_path = os.path.join(base_dir, "output", "energy_total")
    energy_time_path = os.path.join(base_dir, "output", "energy_time")
    ml_energy_path = os.path.join(base_dir, "output", "ml_energy")

    energy_total_df = pd.read_parquet(energy_total_path)
    energy_time_df = pd.read_parquet(energy_time_path)
    ml_energy_df = pd.read_parquet(ml_energy_path)

    energy_time_df["window_start"] = pd.to_datetime(energy_time_df["window_start"])
    energy_time_df["window_end"] = pd.to_datetime(energy_time_df["window_end"])

    # Optional penyesuaian waktu lokal Indonesia (WIB)
    # Jika waktu di grafik sudah benar, ubah USE_TIME_OFFSET = False
    USE_TIME_OFFSET = True
    TIME_OFFSET_HOURS = 7

    if USE_TIME_OFFSET:
        energy_time_df["window_start"] = energy_time_df["window_start"] + pd.Timedelta(hours=TIME_OFFSET_HOURS)
        energy_time_df["window_end"] = energy_time_df["window_end"] + pd.Timedelta(hours=TIME_OFFSET_HOURS)

    return energy_total_df, energy_time_df, ml_energy_df


def train_model(ml_energy_df):
    X = ml_energy_df[["hour"]]
    y = ml_energy_df["power_usage"]

    model = LinearRegression()
    model.fit(X, y)
    return model


def format_kwh(value):
    return f"{value:,.0f} kWh"


def main():
    try:
        energy_total_df, energy_time_df, ml_energy_df = load_data()
    except Exception as e:
        st.error("Gagal membaca file Parquet.")
        st.warning("Pastikan file `main_uts_230104040228.py` sudah dijalankan dan output Parquet sudah terbentuk.")
        st.exception(e)
        return

    sectors = sorted(energy_time_df["sector"].unique())

    # ========================================================
    # SIDEBAR
    # ========================================================
    st.sidebar.markdown("## 🎛️ Filter Dashboard")

    selected_sector = st.sidebar.selectbox(
        "Pilih Sektor",
        sectors
    )

    prediction_hour = st.sidebar.number_input(
        "Masukkan jam untuk prediksi",
        min_value=0,
        max_value=23,
        value=10,
        step=1
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div class="sidebar-box">
        <b>Project</b><br>
        UTS_BIGDATA_ENERGY_230104040228
        <br><br>
        <b>Data Source</b><br>
        Hasil Spark Processing yang disimpan dalam format Parquet.
        <br><br>
        <b>Tools</b><br>
        PySpark, Parquet, Plotly, Streamlit, Scikit-Learn
    </div>
    """, unsafe_allow_html=True)

    # ========================================================
    # FILTERED DATA
    # ========================================================
    filtered_time_df = energy_time_df[energy_time_df["sector"] == selected_sector].copy()
    selected_total_df = energy_total_df[energy_total_df["sector"] == selected_sector]

    selected_total_usage = float(selected_total_df["total_power_usage"].iloc[0])
    overall_total_usage = float(energy_total_df["total_power_usage"].sum())
    average_usage = float(filtered_time_df["total_power_usage"].mean())

    max_usage_row = filtered_time_df.sort_values("total_power_usage", ascending=False).iloc[0]
    max_sector_usage = float(max_usage_row["total_power_usage"])
    max_window_start = max_usage_row["window_start"]
    max_window_end = max_usage_row["window_end"]

    selected_sector_share = (selected_total_usage / overall_total_usage) * 100

    # ========================================================
    # MACHINE LEARNING
    # ========================================================
    model = train_model(ml_energy_df)
    predicted_usage = float(model.predict(pd.DataFrame({"hour": [prediction_hour]}))[0])

    highest_hour_row = ml_energy_df.sort_values("power_usage", ascending=False).iloc[0]
    highest_hour = int(highest_hour_row["hour"])
    highest_power_usage = float(highest_hour_row["power_usage"])

    # ========================================================
    # HEADER / HERO
    # ========================================================
    st.markdown(f"""
    <div class="hero-box">
        <div class="hero-title">⚡ Smart Energy Consumption Analytics</div>
        <div class="hero-subtitle">
            Dashboard ini menampilkan hasil pipeline Big Data untuk analisis konsumsi energi 
            pada beberapa sektor industri dan residensial. Sistem dibangun menggunakan 
            <b>PySpark</b> untuk pemrosesan data, <b>Parquet</b> untuk penyimpanan, 
            <b>Plotly</b> untuk visualisasi, dan <b>Linear Regression</b> untuk forecasting konsumsi energi.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ========================================================
    # KPI
    # ========================================================
    st.markdown('<div class="section-title">📌 Ringkasan Konsumsi Energi</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Total Konsumsi {selected_sector}</div>
            <div class="metric-value">{selected_total_usage:,.0f} kWh</div>
            <div class="metric-note">Kontribusi {selected_sector_share:.2f}% dari total seluruh sektor</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Total Semua Sektor</div>
            <div class="metric-value">{overall_total_usage:,.0f} kWh</div>
            <div class="metric-note">Akumulasi seluruh konsumsi energi dari dataset</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Rata-rata per 10 Menit</div>
            <div class="metric-value">{average_usage:,.0f} kWh</div>
            <div class="metric-note">Rata-rata konsumsi energi sektor terpilih per interval waktu</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Puncak Konsumsi Sektor</div>
            <div class="metric-value">{max_sector_usage:,.0f} kWh</div>
            <div class="metric-note">{max_window_start.strftime('%H:%M')} - {max_window_end.strftime('%H:%M')}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ========================================================
    # TABS
    # ========================================================
    tab1, tab2, tab3 = st.tabs(["📈 Overview", "📊 Forecasting", "🗂️ Data Detail"])

    # ========================================================
    # TAB 1 OVERVIEW
    # ========================================================
    with tab1:
        st.markdown(
            f'<div class="section-title">Grafik Tren Konsumsi Energi - {selected_sector}</div>',
            unsafe_allow_html=True
        )

        fig_line = px.line(
            filtered_time_df,
            x="window_start",
            y="total_power_usage",
            markers=True,
            title=f"Tren Konsumsi Energi Tiap 10 Menit - {selected_sector}",
            labels={
                "window_start": "Waktu",
                "total_power_usage": "Total Konsumsi Energi (kWh)"
            },
            template="plotly_white"
        )

        fig_line.update_layout(
            title_font=dict(size=18),
            xaxis_title="Waktu",
            yaxis_title="Total Konsumsi Energi (kWh)",
            hovermode="x unified",
            margin=dict(l=20, r=20, t=60, b=20)
        )

        st.plotly_chart(fig_line, use_container_width=True)

        st.markdown(
            '<div class="section-title">Perbandingan Total Konsumsi Energi Per Sektor</div>',
            unsafe_allow_html=True
        )

        fig_bar = px.bar(
            energy_total_df,
            x="sector",
            y="total_power_usage",
            text="total_power_usage",
            title="Total Konsumsi Energi Per Sektor",
            labels={
                "sector": "Sektor",
                "total_power_usage": "Total Konsumsi Energi (kWh)"
            },
            template="plotly_white"
        )

        fig_bar.update_traces(
            texttemplate="%{text:,.0f}",
            textposition="outside"
        )

        fig_bar.update_layout(
            title_font=dict(size=18),
            xaxis_title="Sektor",
            yaxis_title="Total Konsumsi Energi (kWh)",
            margin=dict(l=20, r=20, t=60, b=20)
        )

        st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown(
            f"""
            <div class="insight-box">
                <b>Insight Singkat:</b><br>
                Sektor <b>{selected_sector}</b> memiliki total konsumsi sebesar 
                <b>{selected_total_usage:,.0f} kWh</b>. 
                Titik konsumsi tertinggi sektor ini terjadi pada rentang waktu 
                <b>{max_window_start.strftime('%H:%M')} - {max_window_end.strftime('%H:%M')}</b> 
                dengan nilai <b>{max_sector_usage:,.0f} kWh</b>.
            </div>
            """,
            unsafe_allow_html=True
        )

    # ========================================================
    # TAB 2 FORECASTING
    # ========================================================
    with tab2:
        st.markdown(
            '<div class="section-title">Forecasting Konsumsi Energi dengan Linear Regression</div>',
            unsafe_allow_html=True
        )

        f1, f2 = st.columns(2)

        with f1:
            st.markdown(f"""
            <div class="card">
                <div class="metric-label">Prediksi Konsumsi pada Jam {prediction_hour}:00</div>
                <div class="metric-value">{predicted_usage:,.2f} kWh</div>
                <div class="metric-note">Hasil estimasi model Linear Regression berdasarkan data per jam</div>
            </div>
            """, unsafe_allow_html=True)

        with f2:
            st.markdown(f"""
            <div class="card">
                <div class="metric-label">Jam Konsumsi Tertinggi</div>
                <div class="metric-value">{highest_hour}:00</div>
                <div class="metric-note">Total konsumsi tertinggi: {highest_power_usage:,.2f} kWh</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        fig_ml = px.line(
            ml_energy_df,
            x="hour",
            y="power_usage",
            markers=True,
            title="Konsumsi Energi Berdasarkan Jam",
            labels={
                "hour": "Jam",
                "power_usage": "Total Konsumsi Energi (kWh)"
            },
            template="plotly_white"
        )

        fig_ml.update_layout(
            title_font=dict(size=18),
            xaxis_title="Jam",
            yaxis_title="Total Konsumsi Energi (kWh)",
            margin=dict(l=20, r=20, t=60, b=20)
        )

        st.plotly_chart(fig_ml, use_container_width=True)

        st.markdown(
            f"""
            <div class="insight-box">
                <b>Analisis Forecasting:</b><br>
                Berdasarkan data hasil agregasi Spark, jam dengan konsumsi energi tertinggi adalah 
                <b>{highest_hour}:00</b> dengan total konsumsi <b>{highest_power_usage:,.2f} kWh</b>.<br><br>
                Untuk jam <b>{prediction_hour}:00</b>, model memprediksi konsumsi energi sebesar 
                <b>{predicted_usage:,.2f} kWh</b>. Informasi ini dapat digunakan sebagai dasar 
                monitoring dan perencanaan efisiensi energi.
            </div>
            """,
            unsafe_allow_html=True
        )

    # ========================================================
    # TAB 3 DATA DETAIL
    # ========================================================
    with tab3:
        st.markdown(
            '<div class="section-title">Data Output Parquet</div>',
            unsafe_allow_html=True
        )

        with st.expander("Lihat Data Total Konsumsi Per Sektor", expanded=True):
            st.dataframe(energy_total_df, use_container_width=True)

        with st.expander("Lihat Data Agregasi Konsumsi Tiap 10 Menit", expanded=False):
            st.dataframe(filtered_time_df, use_container_width=True)

        with st.expander("Lihat Dataset Forecasting Berdasarkan Jam", expanded=False):
            st.dataframe(ml_energy_df, use_container_width=True)

    # ========================================================
    # FOOTER
    # ========================================================
    st.markdown(f"""
    <div class="footer-box">
        <b>Project:</b> UTS_BIGDATA_ENERGY_230104040228<br>
        <b>Mahasiswa:</b> 230104040228<br>
        <b>Sektor Terpilih:</b> {selected_sector}<br>
        <b>Tools:</b> PySpark, Parquet, Plotly, Streamlit, Scikit-Learn
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()