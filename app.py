
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go
import plotly.express as px

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURACIÓN DE LA PÁGINA
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Simulador Ayudas Digitalización",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═══════════════════════════════════════════════════════════════════════════
# CARGAR MODELO Y DATOS
# ═══════════════════════════════════════════════════════════════════════════
@st.cache_resource
def cargar_modelo():
    return joblib.load('modelo_xgboost.joblib')

@st.cache_data
def cargar_datos():
    with open('feature_names.json', 'r', encoding='utf-8') as f:
        feature_names = json.load(f)
    with open('opciones_categoricas.json', 'r', encoding='utf-8') as f:
        opciones = json.load(f)
    with open('estadisticas.json', 'r', encoding='utf-8') as f:
        stats = json.load(f)
    with open('importancia_shap.json', 'r', encoding='utf-8') as f:
        shap_imp = json.load(f)
    return feature_names, opciones, stats, shap_imp

modelo = cargar_modelo()
feature_names, opciones, stats, shap_importancia = cargar_datos()

# ═══════════════════════════════════════════════════════════════════════════
# FUNCIONES AUXILIARES
# ═══════════════════════════════════════════════════════════════════════════
def crear_features(territorio, sector, categoria, tematica, 
                   mejoras_productividad, mejoras_competitividad,
                   mejoras_sostenibilidad, mejoras_ambiental,
                   tiene_tech, num_tecnologias, es_avanzada, 
                   importe_k, proyecto_estrategico):
    """Crea el vector de features para el modelo"""

    # Inicializar todas las features a 0
    features = {name: 0.0 for name in feature_names}

    # Variables categóricas (one-hot)
    if f'TTHH_{territorio}' in features:
        features[f'TTHH_{territorio}'] = 1.0
    if f'Categoría_{categoria}' in features:
        features[f'Categoría_{categoria}'] = 1.0
    if f'Temática_{tematica}' in features:
        features[f'Temática_{tematica}'] = 1.0
    if f'Sector_agrupado_{sector}' in features:
        features[f'Sector_agrupado_{sector}'] = 1.0

    # Variables numéricas
    features['total_mejoras'] = float(mejoras_productividad + mejoras_competitividad + 
                                       mejoras_sostenibilidad + mejoras_ambiental)
    features['total_tecnologias'] = float(num_tecnologias)
    features['tiene_tech_4.0'] = float(tiene_tech)
    features['es_linea_avanzada'] = float(es_avanzada)
    features['importe_solicitado_k'] = float(importe_k)
    features['proyecto estratégico'] = float(proyecto_estrategico)

    # Mejoras individuales
    features['Mejoras en la productividad'] = float(mejoras_productividad)
    features['Mejoras en la competitividad'] = float(mejoras_competitividad)
    features['Mejoras en la sostenibilidad'] = float(mejoras_sostenibilidad)
    features['Mejoras en los aspectos ambientales'] = float(mejoras_ambiental)

    # Crear DataFrame con el orden correcto
    df_pred = pd.DataFrame([features])[feature_names]

    return df_pred

# ═══════════════════════════════════════════════════════════════════════════
# INTERFAZ PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════
st.title("🏢 Simulador de Ayudas a la Digitalización")
st.markdown("**Programa de Ayudas a la Digitalización del Sector Agroalimentario (2022-2025)**")

# Pestañas principales
tab1, tab2, tab3 = st.tabs(["🎯 Predicción Individual", "📊 Simulación Convocatoria", "ℹ️ Información del Modelo"])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1: PREDICCIÓN INDIVIDUAL
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Predicción Individual de Solicitud")
    st.markdown("Introduzca las características de la solicitud para obtener una estimación de la probabilidad de concesión.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Datos del Solicitante")

        territorio = st.selectbox("Territorio", opciones['territorios'])
        sector = st.selectbox("Sector / Actividad", sorted(opciones['sectores']))
        categoria = st.selectbox("Categoría de Empresa", opciones['categorias'])
        tematica = st.selectbox("Temática del Proyecto", sorted(opciones['tematicas']))
        linea = st.selectbox("Línea de Ayuda", ["3A) Fase de iniciación", "3B) Fase avanzada"])
        es_avanzada = 1 if "3B" in linea else 0

        importe = st.number_input("Importe Solicitado (€)", min_value=0, max_value=500000, value=25000, step=1000)
        importe_k = importe / 1000

        proyecto_estrategico = st.checkbox("¿Es proyecto estratégico?")

    with col2:
        st.subheader("✅ Mejoras del Proyecto")

        mejoras_productividad = st.checkbox("Mejoras en la productividad", value=True)
        mejoras_competitividad = st.checkbox("Mejoras en la competitividad")
        mejoras_sostenibilidad = st.checkbox("Mejoras en la sostenibilidad", value=True)
        mejoras_ambiental = st.checkbox("Mejoras en aspectos ambientales", value=True)

        total_mejoras = sum([mejoras_productividad, mejoras_competitividad, 
                            mejoras_sostenibilidad, mejoras_ambiental])

        st.markdown(f"**Total mejoras marcadas: {total_mejoras} de 4**")

        st.subheader("🔧 Tecnologías 4.0")

        tech_ia = st.checkbox("Inteligencia Artificial / Machine Learning / Visión artificial")
        tech_blockchain = st.checkbox("Blockchain")
        tech_bigdata = st.checkbox("Big Data / Business Intelligence")
        tech_sensorica = st.checkbox("Sensórica")
        tech_ciber = st.checkbox("Ciberseguridad")
        tech_robotica = st.checkbox("Robótica")
        tech_drones = st.checkbox("Posicionamiento global / Drones")

        num_tecnologias = sum([tech_ia, tech_blockchain, tech_bigdata, tech_sensorica,
                               tech_ciber, tech_robotica, tech_drones])
        tiene_tech = 1 if num_tecnologias > 0 else 0

        st.markdown(f"**Total tecnologías 4.0: {num_tecnologias} de 7**")

    st.markdown("---")

    # Botón de predicción
    if st.button("🔮 REALIZAR PREDICCIÓN", type="primary", use_container_width=True):

        # Crear features
        X_pred = crear_features(
            territorio, sector, categoria, tematica,
            int(mejoras_productividad), int(mejoras_competitividad),
            int(mejoras_sostenibilidad), int(mejoras_ambiental),
            tiene_tech, num_tecnologias, es_avanzada,
            importe_k, int(proyecto_estrategico)
        )

        # Realizar predicción
        prob_denegacion = modelo.predict_proba(X_pred)[0][1]
        prob_concesion = 1 - prob_denegacion
        prediccion = "CONCESIÓN" if prob_concesion >= 0.5 else "DENEGACIÓN"

        # Mostrar resultados
        st.markdown("---")
        st.subheader("📊 Resultado de la Predicción")

        col_res1, col_res2 = st.columns(2)

        with col_res1:
            if prob_concesion >= 0.7:
                st.success(f"### ✅ Probabilidad de CONCESIÓN: {prob_concesion*100:.1f}%")
            elif prob_concesion >= 0.5:
                st.warning(f"### ⚠️ Probabilidad de CONCESIÓN: {prob_concesion*100:.1f}%")
            else:
                st.error(f"### ❌ Probabilidad de DENEGACIÓN: {prob_denegacion*100:.1f}%")

        with col_res2:
            # Gráfico de gauge
            fig = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob_concesion * 100,
                title = {'text': "Probabilidad de Concesión"},
                gauge = {
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "darkgreen" if prob_concesion >= 0.7 else "orange" if prob_concesion >= 0.5 else "red"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightcoral"},
                        {'range': [50, 70], 'color': "lightyellow"},
                        {'range': [70, 100], 'color': "lightgreen"}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 4},
                        'thickness': 0.75,
                        'value': 50
                    }
                }
            ))
            fig.update_layout(height=250)
            st.plotly_chart(fig, use_container_width=True)

        # Factores de la predicción
        st.subheader("📋 Factores que influyen en la predicción")

        col_f1, col_f2 = st.columns(2)

        with col_f1:
            st.markdown("**✅ Factores favorables:**")
            factores_favor = []
            if total_mejoras >= 3:
                factores_favor.append(f"• Marca {total_mejoras} mejoras (factor más importante)")
            if tiene_tech:
                factores_favor.append(f"• Incluye {num_tecnologias} tecnología(s) 4.0")
            if es_avanzada:
                factores_favor.append("• Línea 3B (fase avanzada)")
            if tematica == "Digitalización y tratamiento de datos":
                factores_favor.append("• Temática con buena tasa histórica")
            if not factores_favor:
                factores_favor.append("• No se identifican factores favorables destacados")
            for f in factores_favor:
                st.markdown(f)

        with col_f2:
            st.markdown("**⚠️ Factores de riesgo:**")
            factores_riesgo = []
            if total_mejoras <= 1:
                factores_riesgo.append(f"• Solo {total_mejoras} mejora(s) marcada(s) (principal riesgo)")
            if sector == "Carpintería y explotación de madera":
                factores_riesgo.append("• Sector con tasa de concesión inferior a la media")
            if sector == "Comercio - Otros":
                factores_riesgo.append("• Sector con dificultades históricas")
            if categoria == "Gran empresa":
                factores_riesgo.append("• Las grandes empresas tienen mayor escrutinio")
            if tematica == "Otros":
                factores_riesgo.append("• Temática genérica (mayor riesgo)")
            if not factores_riesgo:
                factores_riesgo.append("• No se identifican factores de riesgo destacados")
            for f in factores_riesgo:
                st.markdown(f)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 2: SIMULACIÓN DE CONVOCATORIA
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Simulación de Convocatoria")
    st.markdown("Estime los resultados agregados de una convocatoria según el perfil de solicitantes esperado.")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Parámetros de la Simulación")

        num_solicitudes = st.slider("Número de solicitudes esperadas", 50, 150, 76)

        st.markdown("**Distribución territorial (%):**")
        pct_gipuzkoa = st.slider("% Gipuzkoa", 0, 100, 58)
        pct_bizkaia = st.slider("% Bizkaia", 0, 100 - pct_gipuzkoa, 21)
        pct_araba = 100 - pct_gipuzkoa - pct_bizkaia
        st.markdown(f"% Araba: {pct_araba}%")

        st.markdown("**Perfil de solicitudes (%):**")
        pct_con_tech = st.slider("% con tecnología 4.0", 0, 100, 48)
        pct_carpinteria = st.slider("% sector Carpintería", 0, 100, 23)
        mejoras_media = st.slider("Media de mejoras marcadas (0-4)", 0.0, 4.0, 2.9, 0.1)

    with col2:
        st.subheader("💰 Parámetros Económicos")

        importe_medio = st.number_input("Importe medio solicitado (€)", 
                                        min_value=5000, max_value=100000, 
                                        value=int(stats['importe_medio_solicitado']), 
                                        step=1000)

        subv_media = st.number_input("Subvención media esperada (€)", 
                                     min_value=5000, max_value=50000, 
                                     value=int(stats['subvencion_media']), 
                                     step=500)

        pct_año_n = st.slider("% gasto en Año N", 30, 70, int(stats['pct_año_n']))

    st.markdown("---")

    if st.button("📊 SIMULAR CONVOCATORIA", type="primary", use_container_width=True):

        # Calcular tasa de concesión estimada basada en perfil
        tasa_base = stats['tasa_concesion_global']

        # Ajustes por factores
        ajuste_tech = (pct_con_tech - 48) * 0.1  # +0.1% por cada punto sobre media
        ajuste_carpinteria = (pct_carpinteria - 23) * -0.15  # -0.15% por cada punto sobre media
        ajuste_mejoras = (mejoras_media - 2.9) * 5  # +5% por cada mejora adicional sobre media

        tasa_estimada = min(max(tasa_base + ajuste_tech + ajuste_carpinteria + ajuste_mejoras, 70), 98)

        # Calcular resultados
        concesiones = int(num_solicitudes * tasa_estimada / 100)
        denegaciones = num_solicitudes - concesiones
        subv_total = concesiones * subv_media
        presup_año_n = subv_total * pct_año_n / 100
        presup_año_n1 = subv_total - presup_año_n

        # Mostrar resultados
        st.subheader("📊 Resultados de la Simulación")

        col_r1, col_r2, col_r3 = st.columns(3)

        with col_r1:
            st.metric("Solicitudes", num_solicitudes)
            st.metric("Tasa de Concesión Estimada", f"{tasa_estimada:.1f}%")

        with col_r2:
            st.metric("Concesiones Esperadas", concesiones)
            st.metric("Denegaciones Esperadas", denegaciones)

        with col_r3:
            st.metric("Presupuesto Total", f"{subv_total/1000:.1f} k€")
            st.metric("Subvención Media", f"{subv_media/1000:.1f} k€")

        st.markdown("---")

        st.subheader("💰 Distribución Presupuestaria")

        col_p1, col_p2 = st.columns(2)

        with col_p1:
            # Tabla de presupuesto
            st.markdown(f"""
            | Concepto | Importe | % |
            |----------|---------|---|
            | **Año N** | {presup_año_n/1000:.1f} k€ | {pct_año_n}% |
            | **Año N+1** | {presup_año_n1/1000:.1f} k€ | {100-pct_año_n}% |
            | **TOTAL** | **{subv_total/1000:.1f} k€** | 100% |
            """)

        with col_p2:
            # Gráfico de distribución
            fig = go.Figure(data=[go.Pie(
                labels=['Año N', 'Año N+1'],
                values=[presup_año_n, presup_año_n1],
                hole=.4,
                marker_colors=['steelblue', 'lightsteelblue']
            )])
            fig.update_layout(
                title="Reparto Presupuestario",
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)

        # Comparación con histórico
        st.subheader("📈 Comparación con Histórico")

        comparacion = pd.DataFrame({
            'Indicador': ['Solicitudes', 'Tasa Concesión', 'Subvención Total (k€)', '% Año N'],
            'Simulación': [num_solicitudes, f"{tasa_estimada:.1f}%", f"{subv_total/1000:.1f}", f"{pct_año_n}%"],
            'Media Histórica': [92, "89.7%", f"{stats['subvencion_media']*82/1000:.1f}", f"{stats['pct_año_n']:.0f}%"],
            '2025': [77, "83.1%", "1,218.0", "48%"]
        })
        st.table(comparacion)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 3: INFORMACIÓN DEL MODELO
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Información del Modelo Predictivo")

    st.subheader("🤖 Características del Modelo")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        | Aspecto | Valor |
        |---------|-------|
        | **Algoritmo** | XGBoost |
        | **Datos de entrenamiento** | 295 solicitudes |
        | **Datos de test** | 74 solicitudes |
        | **Variables predictoras** | 37 |
        | **Período histórico** | 2022-2025 |
        """)

    with col2:
        st.markdown("""
        | Métrica | Valor |
        |---------|-------|
        | **ROC-AUC** | 89.0% |
        | **Precision** | 100% |
        | **Recall** | 62.5% |
        | **F1-Score** | 76.9% |
        """)

    st.subheader("📊 Importancia de Variables (SHAP)")

    # Gráfico de importancia SHAP
    df_shap = pd.DataFrame(shap_importancia)
    df_shap = df_shap.sort_values('Importancia SHAP', ascending=True).tail(10)

    fig = px.bar(df_shap, x='Importancia SHAP', y='Variable', orientation='h',
                 title='Top 10 Variables más Importantes')
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📋 Interpretación")

    st.markdown("""
    **Factores que FAVORECEN la concesión:**
    - ✅ Marcar 3-4 mejoras en la solicitud (factor más importante)
    - ✅ Incluir tecnologías 4.0 en el proyecto
    - ✅ Temática "Digitalización y tratamiento de datos"
    - ✅ Línea 3B (fase avanzada)

    **Factores que AUMENTAN el riesgo de denegación:**
    - ⚠️ Marcar 0-1 mejoras (principal señal de alerta)
    - ⚠️ Sector Carpintería y Madera
    - ⚠️ Categoría "Gran empresa"
    - ⚠️ Temática "Otros"
    - ⚠️ Sector "Comercio - Otros"
    """)

    st.subheader("⚠️ Limitaciones")

    st.warning("""
    **Este modelo tiene limitaciones que deben considerarse:**

    - Entrenado con solo 38 casos de denegación (muestra pequeña)
    - No contempla factores cualitativos (calidad de la memoria técnica)
    - Basado en datos históricos que pueden no reflejar cambios futuros en los criterios
    - Las predicciones son orientativas, no determinantes
    """)

# ═══════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <small>Simulador desarrollado con datos del programa de Ayudas a la Digitalización (2022-2025)<br>
    Modelo predictivo: XGBoost | Interpretabilidad: SHAP</small>
</div>
""", unsafe_allow_html=True)
