import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import minimize
from sparc_data import SPARC_DATABASE
from vacuum_physics import model_velocity_knudsen, get_combined_knudsen
from vacuum_calibration import calibrate_vacuum_parameters
# Добавить к вашим импортам в начале файла
#from vacuum_stats import calculate_global_mape_stats, find_best_calibration_galaxy
from vacuum_stats import (
    calculate_global_mape_stats,
    find_best_calibration_galaxy,
    evaluate_all_calibrators_distribution,
    calculate_astrophysical_benchmarks,
    scan_alpha_lambda_grid
)


from vacuum_groups import calculate_and_display_group_stats

# Настройка страницы веб-интерфейса
st.set_page_config(page_title="SPARC Vacuum Model", layout="wide")
st.title("🛸 Интерактивная модель упругого вакуума Соклакова")
st.markdown("### Верификация кривых вращения каталога SPARC на базе механики сплошных сред")


# --- 2. ИСТИННЫЕ ДАННЫЕ ИЗ КАТАЛОГА SPARC ---
def get_exact_sparc_data(galaxy_name):
    g = SPARC_DATABASE[galaxy_name]
    
    # Считаем суммарный барионный профиль скорости по Ньютону из чистых компонентов
    vbul = g.get("Vbul", 0.0)
    vbar = np.sqrt(g["Vgas"]**2 + 0.5 * g["Vdisk"]**2 + 0.7 * vbul**2)
#   vbar = np.sqrt(g["Vgas"]**2 + 0.5 * g["Vdisk"]**2) #старая версия
    
    
    # Считаем эталонный профиль барионной массы
    G_const = 4.30091e-6
#   m_bar = (vbar**2) * (g["R"] * 1000) / G_const / 1e9
    m_bar = (vbar**2) * (g["R"]) / G_const / 1e9
#   m_bar = np.maximum(m_bar, 1e-3) # Защита центра от нуля
    m_bar = np.maximum(m_bar, 1e-6) # Защита центра от нуля
    
    return g["R"], g["Vobs"], vbar, m_bar, g["R_d"], g["z_c"], g["M_bh"]


# --- 3. ИНТЕРАКТИВНАЯ БОКОВАЯ ПАНЕЛЬ УПРАВЛЕНИЯ ---
st.sidebar.header("🎛️ Глобальные параметры среды")

alpha = st.sidebar.slider(
    "Степень стабилизации плато (alpha):", 
    min_value=0.05, max_value=0.50, value=0.18, step=0.01
)

lambda_0_fixed = st.sidebar.slider(
    "Масштаб квантов вакуума (lambda_0):", 
    min_value=1e-5, max_value=2e-4, value=5e-5, step=1e-5, format="%.5f"
#   min_value=0.01, max_value=0.20, value=0.05, step=0.01
)

# --- 4. ДИНАМИЧЕСКИЙ ВЫБОР ГАЛАКТИКИ ДЛЯ КАЛИБРОВКИ ---
st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Настройка калибровки")

# Перебираем базу и находим имя лучшей галактики для текущих ползунков alpha и lambda_0
dummy_params = [0.0, lambda_0_fixed]  # k_shear откалибруется внутри
best_galaxy_found = find_best_calibration_galaxy(
    SPARC_DATABASE, dummy_params, alpha, 
    get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters
)

# Передаем найденное имя как index по умолчанию в ваш селектбокс
galaxies_keys = list(SPARC_DATABASE.keys())
default_index = galaxies_keys.index(best_galaxy_found) if best_galaxy_found in galaxies_keys else 0

calibration_galaxy = st.sidebar.selectbox(
    "Опорная галактика для калибровки:",
    galaxies_keys,
    index=default_index
)



R_cal, Vobs_cal, Vbar_cal, M_cal, Rd_cal, zc_cal, Mbh_cal = get_exact_sparc_data(calibration_galaxy)

k_shear_calibrated = calibrate_vacuum_parameters(R_cal, Vobs_cal, Vbar_cal, M_cal, Rd_cal, zc_cal, Mbh_cal, alpha, lambda_0_fixed)
final_params = [k_shear_calibrated, lambda_0_fixed]



st.sidebar.subheader("📈 Результаты калибровки:")
st.sidebar.code(f"k_shear: {k_shear_calibrated:.6f}\nlambda_0: {lambda_0_fixed:.6f}")

# --- ЕДИНАЯ ФУНКЦИЯ ОТРИСОВКИ БЛОКА СТАТИСТИКИ И ГРУПП ---
def render_stats_block(title_prefix, quality_filter=None, show_best_cal=False):
    stats = calculate_global_mape_stats(
        SPARC_DATABASE, calibration_galaxy, final_params, alpha,
        get_exact_sparc_data, model_velocity_knudsen, quality_filter=quality_filter
    )
    if stats:
        st.sidebar.markdown("---")
        st.sidebar.subheader(f"📊 {title_prefix} ({stats['count']} г.):")
        st.sidebar.metric(label="Среднее значение MAPE", value=f"{stats['mean']:.2f}%")
        st.sidebar.metric(label="Медианное значение MAPE", value=f"{stats['median']:.2f}%")
        if show_best_cal:
            st.sidebar.markdown(f"<p style='font-size:12px; color:#4F8BF9; margin-top:-10px; margin-bottom:10px;'>🏆 Лучшая калибровка: <b>{best_galaxy_found}</b></p>", unsafe_allow_html=True)
        st.sidebar.metric(label="Максимальное MAPE", value=f"{stats['max_value']:.2f}%")
        st.sidebar.markdown(f"<p style='font-size:11px; color:gray; margin-top:-15px; margin-bottom:10px;'>Галактика: <b>{stats['max_name']}</b></p>", unsafe_allow_html=True)
        st.sidebar.metric(label="Минимальное MAPE", value=f"{stats['min_value']:.2f}%")
        st.sidebar.markdown(f"<p style='font-size:11px; color:gray; margin-top:-15px; margin-bottom:10px;'>Галактика: <b>{stats['min_name']}</b></p>", unsafe_allow_html=True)
        st.sidebar.metric(label="Стандартное отклонение", value=f"{stats['std']:.2f}%")

        calculate_and_display_group_stats(
            SPARC_DATABASE, calibration_galaxy, final_params, alpha,
            get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters,
            quality_filter=quality_filter
        )

# 1. Полная выборка (все 174 галактики)
render_stats_block("Статистика по выборке", quality_filter=None, show_best_cal=True)

# 2. Эталонная выборка высокого качества (Q = 1)
render_stats_block("Выборка высокого качества Q=1", quality_filter=1, show_best_cal=False)

@st.cache_data
def get_cached_cv_stats(_db, lam, alp):
    return evaluate_all_calibrators_distribution(_db, [0.0, lam], alp, get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters)
cv_dist = get_cached_cv_stats(SPARC_DATABASE, lambda_0_fixed, alpha)
st.markdown("#### 📊 Перекрёстная проверка по всем 175 калибраторам (All-175 Leave-One-In)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Медиана MAPE (25-й квантиль)", f"{cv_dist['med_p25']:.2f}%")
c2.metric("Медиана MAPE (50-й, центр)", f"{cv_dist['med_p50']:.2f}%")
c3.metric("Медиана MAPE (75-й квантиль)", f"{cv_dist['med_p75']:.2f}%")
c4.metric("Среднее MAPE (50-й квантиль)", f"{cv_dist['mean_p50']:.2f}%")
st.markdown("---")
# --- АСТРОФИЗИЧЕСКИЕ БЕНЧМАРКИ ДЛЯ v3 (chi2_red, AIC, BIC, RAR, BTFR + MOND & NFW) ---
st.markdown("#### 🔭 Астрофизические бенчмарки (валидационная выборка SPARC)")

sigma_sys = st.slider(
    "Систематическая погрешность барионной модели σ_sys (км/с, в квадратуре к errV):",
    min_value=0.0, max_value=15.0, value=7.0, step=0.5,
    help="Учитывает некруговые движения газа, бары и вариации M/L при фиксированных D и i (стандарт Li et al. 2020: 5–10 км/с)."
)

bench_all = calculate_astrophysical_benchmarks(
    SPARC_DATABASE, calibration_galaxy, final_params, alpha,
    get_exact_sparc_data, model_velocity_knudsen, quality_filter=None, k_global=3, sigma_sys=sigma_sys
)
bench_q1 = calculate_astrophysical_benchmarks(
    SPARC_DATABASE, calibration_galaxy, final_params, alpha,
    get_exact_sparc_data, model_velocity_knudsen, quality_filter=1, k_global=3, sigma_sys=sigma_sys
)

if bench_all:
    b1, b2, b3, b4, b5 = st.columns(5)
    b1.metric(
        f"Медиана χ²_red (σ_sys={sigma_sys:.1f})",
        f"{bench_all['median_chi2_sys_red']:.2f}",
        f"MOND: {bench_all['median_chi2_mond_red']:.2f} | NFW: {bench_all['median_chi2_nfw_red']:.2f}"
    )
    b2.metric(
        "Медиана χ²_red (чистый errV)",
        f"{bench_all['median_chi2_red']:.2f}",
        f"Q=1: {bench_q1['median_chi2_red']:.2f}" if bench_q1 else None
    )
    b3.metric(
        "RAR разброс σ (dex)",
        f"{bench_all['rar_scatter_dex']:.3f}",
        f"MOND: {bench_all['rar_scatter_mond_dex']:.3f} | NFW: {bench_all['rar_scatter_nfw_dex']:.3f}"
    )
    b4.metric("BTFR разброс V (dex)", f"{bench_all['btfr_v_scatter_dex']:.3f}")
    b5.metric("Выигрыш ΔBIC по сложности vs ΛCDM", f"+{bench_all['delta_bic_complexity_vs_cdm']:.0f}", f"k={bench_all['k_model']} против {bench_all['k_cdm']}")

    with st.expander("📈 Показать диаграмму RAR (с кривыми MOND и NFW) и гистограмму χ²_red", expanded=True):
        col_rar, col_hist = st.columns(2)
        with col_rar:
            fig_rar = go.Figure()
            # Наблюдения SPARC
            fig_rar.add_trace(go.Scatter(
                x=bench_all["log_g_bar"], y=bench_all["log_g_obs"],
                mode='markers', name='SPARC (наблюдения)',
                marker=dict(color='rgba(0,0,0,0.22)', size=4)
            ))
            # NFW (ΛCDM без подгонки)
            fig_rar.add_trace(go.Scatter(
                x=bench_all["log_g_bar"], y=bench_all["log_g_nfw"],
                mode='markers', name=f"NFW (σ={bench_all['rar_scatter_nfw_dex']:.3f} dex)",
                marker=dict(color='rgba(160,80,220,0.35)', size=4)
            ))
            # Классический MOND
            sort_idx = np.argsort(bench_all["log_g_bar"])
            fig_rar.add_trace(go.Scatter(
                x=bench_all["log_g_bar"][sort_idx], y=bench_all["log_g_mond"][sort_idx],
                mode='lines', name=f"MOND RAR (σ={bench_all['rar_scatter_mond_dex']:.3f} dex)",
                line=dict(color='green', width=2.2)
            ))
            # Наша модель (Максвелл-Кнудсен)
            fig_rar.add_trace(go.Scatter(
                x=bench_all["log_g_bar"], y=bench_all["log_g_mod"],
                mode='markers', name=f"Вакуум (σ={bench_all['rar_scatter_dex']:.3f} dex)",
                marker=dict(color='rgba(255,40,40,0.45)', size=4)
            ))
            # Линия Ньютона 1:1
            g_line = np.linspace(np.min(bench_all["log_g_bar"]), np.max(bench_all["log_g_bar"]), 100)
            fig_rar.add_trace(go.Scatter(
                x=g_line, y=g_line, mode='lines', name='1:1 (Ньютон)',
                line=dict(color='blue', dash='dash', width=1.5)
            ))
            fig_rar.update_layout(
                title="RAR: Вакуум против MOND и NFW",
                xaxis_title="log10(g_bar) [км²/с²/кпк]",
                yaxis_title="log10(g_obs / g_mod) [км²/с²/кпк]",
                height=400, margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01, bgcolor="rgba(255,255,255,0.7)")
            )
            st.plotly_chart(fig_rar, use_container_width=True)

        with col_hist:
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=np.clip(bench_all["chi2_sys_red_array"], 0, 15),
                nbinsx=30, name=f'С учётом σ_sys={sigma_sys:.1f} км/с',
                marker_color='#2E8B57', opacity=0.75
            ))
            fig_hist.add_trace(go.Histogram(
                x=np.clip(bench_all["chi2_red_array"], 0, 15),
                nbinsx=30, name='Только формальный errV',
                marker_color='#4F8BF9', opacity=0.55
            ))
            fig_hist.update_layout(
                barmode='overlay',
                title=f"Распределение χ²_red (медиана = {bench_all['median_chi2_sys_red']:.2f} против {bench_all['median_chi2_red']:.2f})",
                xaxis_title="χ²_red (обрезано на 15)",
                yaxis_title="Число галактик",
                height=400, margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99, bgcolor="rgba(255,255,255,0.7)")
            )
            st.plotly_chart(fig_hist, use_container_width=True)
st.markdown("---")

# --- 4.5. 2D-АНАЛИЗ ЧУВСТВИТЕЛЬНОСТИ (alpha, lambda_0) ДЛЯ ПРЕПРИНТА 3 ---
with st.expander("🧪 2D-скан чувствительности (alpha, lambda_0) — плато устойчивости и оптимизация карликов", expanded=False):
    st.caption("Перебирает сетку (alpha, lambda_0) с автоматической перекалибровкой k_shear по выбранной опорной галактике.")
    sc1, sc2, sc3 = st.columns([2, 2, 1])
    grid_res = sc1.select_slider("Разрешение сетки:", options=["Быстро (7×7)", "Стандарт (11×11)", "Детально (15×15)"], value="Стандарт (11×11)")
    metric_choice = sc2.selectbox("Метрика для левой тепловой карты:", ["Медиана MAPE (все 174, %)", "RAR разброс σ (dex)", "Калиброванный k_shear"])
    run_scan = sc3.button("🚀 Запустить 2D-скан", use_container_width=True)

    @st.cache_data
    def get_cached_2d_scan(_db, cal_g, n_pts):
        a_grid = np.linspace(0.08, 0.36, n_pts)
        l_grid = np.geomspace(1e-5, 2e-4, n_pts)
        return scan_alpha_lambda_grid(
            _db, cal_g, a_grid, l_grid,
            get_exact_sparc_data, model_velocity_knudsen, calibrate_vacuum_parameters
        )

    if run_scan or "scan_2d_done" in st.session_state:
        st.session_state["scan_2d_done"] = True
        n_map = {"Быстро (7×7)": 7, "Стандарт (11×11)": 11, "Детально (15×15)": 15}
        scan_res = get_cached_2d_scan(SPARC_DATABASE, calibration_galaxy, n_map[grid_res])

        l_labels = [f"{v:.1e}" for v in scan_res["lambda_grid"]]
        a_labels = [f"{v:.2f}" for v in scan_res["alpha_grid"]]

        if metric_choice == "Медиана MAPE (все 174, %)":
            z_left = scan_res["mape_med"]
            title_left = "Глобальный медианный MAPE (%)"
            cscale_left = "Viridis_r"
        elif metric_choice == "RAR разброс σ (dex)":
            z_left = scan_res["rar_dex"]
            title_left = "RAR разброс σ (dex)"
            cscale_left = "Cividis_r"
        else:
            z_left = scan_res["kshear"]
            title_left = "Откалиброванный k_shear"
            cscale_left = "Plasma"

        hm1, hm2 = st.columns(2)
        with hm1:
            fig_hm1 = go.Figure(data=go.Heatmap(
                z=z_left, x=l_labels, y=a_labels, colorscale=cscale_left,
                text=np.round(z_left, 3 if "RAR" in title_left or "k_shear" in title_left else 1),
                texttemplate="%{text}", textfont={"size": 10}
            ))
            fig_hm1.update_layout(
                title=title_left, xaxis_title="lambda_0", yaxis_title="alpha",
                height=420, margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig_hm1, use_container_width=True)

        with hm2:
            fig_hm2 = go.Figure(data=go.Heatmap(
                z=scan_res["dwarf_mape"], x=l_labels, y=a_labels, colorscale="Magma_r",
                text=np.round(scan_res["dwarf_mape"], 1),
                texttemplate="%{text}", textfont={"size": 10}
            ))
            fig_hm2.update_layout(
                title="Медиана MAPE карликов (Vmax < 80 км/с, %)",
                xaxis_title="lambda_0", yaxis_title="alpha",
                height=420, margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig_hm2, use_container_width=True)

        # Вывод лучшей точки для карликов и для ансамбля
        idx_min_all = np.unravel_index(np.argmin(scan_res["mape_med"]), scan_res["mape_med"].shape)
        idx_min_dw = np.unravel_index(np.nanargmin(scan_res["dwarf_mape"]), scan_res["dwarf_mape"].shape)
        st.info(
            f"**Минимум по всем 174 галактикам:** MAPE = {scan_res['mape_med'][idx_min_all]:.2f}% "
            f"(RAR = {scan_res['rar_dex'][idx_min_all]:.3f} dex) при α = {scan_res['alpha_grid'][idx_min_all[0]]:.2f}, "
            f"λ₀ = {scan_res['lambda_grid'][idx_min_all[1]]:.2e} (k_shear = {scan_res['kshear'][idx_min_all]:.4f}).\n\n"
            f"**Минимум по карликам (CDW+LDW):** MAPE = {scan_res['dwarf_mape'][idx_min_dw]:.2f}% "
            f"при α = {scan_res['alpha_grid'][idx_min_dw[0]]:.2f}, λ₀ = {scan_res['lambda_grid'][idx_min_dw[1]]:.2e} "
            f"(глобальный MAPE в этой точке = {scan_res['mape_med'][idx_min_dw]:.2f}%)."
        )
st.markdown("---")

# --- 5. МАТРИЧНЫЙ ВЫВОД ВСЕХ 6 ГАЛАКТИК ---
#galaxies_list = list(SPARC_DATABASE.keys())
all_galaxies = list(SPARC_DATABASE.keys())
per_page = 20
page = st.number_input("Страница каталога (по 20 галактик):", min_value=1, max_value=int(np.ceil(len(all_galaxies) / per_page)), value=1)
galaxies_list = all_galaxies[(page - 1) * per_page : page * per_page]
#galaxies_list = list(SPARC_DATABASE.keys())[:4]  # Временный лимит на 4 графика


for row_idx in range(int(np.ceil(len(galaxies_list) / 2))):
    col1, col2 = st.columns(2)
    for col_idx, current_col in enumerate([col1, col2]):
        if (row_idx * 2 + col_idx) >= len(galaxies_list):
            break
        g_name = galaxies_list[row_idx * 2 + col_idx]
        
        R, Vobs, Vbar, M_bar, R_d, z_c, M_bh = get_exact_sparc_data(g_name)
        # Рассчитываем скорость
        V_mod = model_velocity_knudsen(final_params, R, Vbar, M_bar, R_d, z_c, M_bh, alpha)
        
        z0_profile = z_c * (1.0 + (R / R_d)**2)
        # Рассчитываем кумулятивную (накопленную) барионную массу в тоннах/массах Солнца по радиусу
        G_const_solar = 4.30091e-6 
#       accumulated_mass_g = (Vbar ** 2) * (R * 1000) / G_const_solar / 1e9
        accumulated_mass_g = (Vbar ** 2) * (R) / G_const_solar / 1e9
        Kn_profile_bh = get_combined_knudsen(lambda_0_fixed, R, M_bar, z0_profile, M_bh)
        

        mape = np.mean(np.abs((Vobs - V_mod) / Vobs)) * 100
        
        with current_col:
            if g_name == calibration_galaxy:
                st.markdown(f"### 🌌 {g_name} 👑 <span style='color:#FFD700; font-size:14px; font-weight:bold;'>[ ОПОРНАЯ ГАЛАКТИКА КАЛИБРОВКИ ]</span>", unsafe_allow_html=True)
            else:
                st.markdown(f"### 🌌 {g_name}")
            
            st.info(f"MAPE: {mape:.2f}%")
            
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.07, specs=[[{"secondary_y": False}], [{"secondary_y": True}]])

            fig.add_trace(go.Scatter(x=R, y=Vobs, mode='markers', name='SPARC', marker=dict(color='black', size=7)), row=1, col=1)
            fig.add_trace(go.Scatter(x=R, y=Vbar, mode='lines', name='Baryons', line=dict(color='blue', dash='dash')), row=1, col=1)
            fig.add_trace(go.Scatter(x=R, y=V_mod, mode='lines', name='Model', line=dict(color='red', width=2.5)), row=1, col=1)
            
            fig.add_trace(go.Scatter(x=R, y=Kn_profile_bh, mode='lines', name='Kn', line=dict(color='orange', width=1.5)), row=2, col=1, secondary_y=False)

            fig.update_layout(height=450, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
            fig.update_yaxes(title_text="Kn / M_bar", type="log", row=2, col=1, secondary_y=False)

            fig.update_yaxes(title_text="Kn", type="log", row=2, col=1)

            # --- НАША НОВАЯ СТРОКА НАСТРОЙКИ ПРАВОЙ ОСИ ДЛЯ ТОЛЩИНЫ ДИСКА ---
# Локальная привязка и калибровка правой линейной оси y3 для толщины текущей галактики

        # Направляем фиолетовый пунктир строго на правую независимую ось нижнего подграфика
            fig.add_trace(go.Scatter(x=R, y=z0_profile, mode='lines', name='z0 Profile', line=dict(color='violet', width=1.7, dash='dot')), row=2, col=1, secondary_y=True)
        # Явно переименовываем текстовый ярлык правой вертикальной оси на нижнем этаже карточки
            fig.update_yaxes(title_text="z0 (kpc)", secondary_y=True, row=2, col=1)

            # Яркая голубая линия накопленной барионной массы на нижнем этаже
            fig.add_trace(go.Scatter(x=R, y=accumulated_mass_g, mode='lines', name='M_bar(R)', line=dict(color='cyan', width=2)), row=2, col=1)

            fig.update_xaxes(title_text="R (kpc)", row=2, col=1)
            
            st.plotly_chart(fig, use_container_width=True)
