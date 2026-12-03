
import streamlit as st
import joblib
import pandas as pd
import re
from pathlib import Path

st.set_page_config(
    page_title="Analizador de Sentimientos | UTH",
    page_icon="💬",
    layout="centered"
)

@st.cache_resource
def cargar_modelo():
    ruta = Path(__file__).parent / "modelo_sentimientos.joblib"
    return joblib.load(ruta)

modelo = cargar_modelo()

st.title("💬 Analizador de Sentimientos")
st.subheader("Inteligencia Artificial en la Nube")
st.caption("Waldina Aguilar Vásquez | UTH | Computación en la Nube")

st.divider()

st.write(
    "Analiza automáticamente reseñas de clientes "
    "mediante procesamiento de lenguaje natural."
)

col1, col2, col3 = st.columns(3)

col1.metric("Registros", "15,000")
col2.metric("Exactitud", "69.23%")
col3.metric("Categorías", "3")

st.info("Escribe una reseña en inglés, idioma utilizado para entrenar el modelo.")

texto = st.text_area(
    "Ingresa una reseña:",
    placeholder="Example: This product is excellent!",
    height=150
)

if st.button("🔍 Analizar Sentimiento", use_container_width=True, type="primary"):

    limpio = texto.lower()
    limpio = re.sub(r"<[^>]+>", " ", limpio)
    limpio = re.sub(r"[^a-z\s]", " ", limpio)
    limpio = re.sub(r"\s+", " ", limpio).strip()

    if not limpio:
        st.warning("Por favor, escribe una reseña válida en inglés.")

    else:
        sentimiento = modelo.predict([limpio])[0]
        probabilidades = modelo.predict_proba([limpio])[0]
        confianza = max(probabilidades) * 100

        st.divider()
        st.subheader("Resultado del análisis")

        if sentimiento == "Positivo":
            st.success("😊 Sentimiento POSITIVO")
        elif sentimiento == "Negativo":
            st.error("😞 Sentimiento NEGATIVO")
        else:
            st.warning("😐 Sentimiento NEUTRAL")

        st.metric("Confianza del modelo", f"{confianza:.2f}%")
        st.progress(float(confianza / 100))

        st.subheader("Distribución de probabilidades")

        resultados = pd.DataFrame({
            "Sentimiento": modelo.classes_,
            "Probabilidad (%)": probabilidades * 100
        })

        st.bar_chart(
            resultados.set_index("Sentimiento")
        )

        st.caption(
            "La predicción es una estimación del modelo "
            "y puede contener errores."
        )

with st.sidebar:
    st.header("📚 Información del proyecto")
    st.write("Universidad Tecnológica de Honduras")
    st.write("**Estudiante:** Waldina Aguilar Vásquez")
    st.write("**Docente:** Ing. Asalia Zavala")
    st.write("**Asignatura:** Computación en la Nube")
    st.divider()
    st.write("**Modelo:** Logistic Regression")
    st.write("**Vectorización:** TF-IDF")
    st.write("**Dataset:** Amazon Fine Food Reviews")
    st.write("**Entrenamiento:** 80%")
    st.write("**Prueba:** 20%")

st.divider()
st.caption("Proyecto académico | UTH 2026")
