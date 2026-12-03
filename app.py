
import streamlit as st
import joblib
import pandas as pd
import re
from pathlib import Path
from deep_translator import MyMemoryTranslator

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
    "Analiza automáticamente reseñas de clientes en español "
    "e inglés mediante procesamiento de lenguaje natural."
)

col1, col2, col3 = st.columns(3)

col1.metric("Registros", "15,000")
col2.metric("Exactitud original", "69.23%")
col3.metric("Categorías", "3")

st.success("🌎 Servicio bilingüe: Español e Inglés")

idioma = st.radio(
    "Selecciona el idioma de tu reseña:",
    ["Español", "Inglés"],
    horizontal=True
)

texto = st.text_area(
    "Ingresa tu reseña:",
    placeholder="Ejemplo: Me encanta este producto.",
    height=150,
    max_chars=450
)

if idioma == "Español":
    st.caption(
        "Se utiliza un servicio externo de traducción. "
        "Evita incluir información personal o confidencial."
    )

if st.button(
    "🔍 Analizar Sentimiento",
    use_container_width=True,
    type="primary"
):

    if not texto.strip():
        st.warning("Por favor, escribe una reseña.")

    else:
        try:
            with st.spinner("Procesando sentimiento..."):

                if idioma == "Español":

                    if len(texto.encode("utf-8")) > 500:
                        st.warning("Escribe una reseña más corta.")
                        st.stop()

                    traducido = MyMemoryTranslator(
                        source="es-ES",
                        target="en-GB"
                    ).translate(texto)

                    if not traducido:
                        raise ValueError(
                            "No se obtuvo una traducción válida."
                        )

                    if "MYMEMORY WARNING" in traducido.upper():
                        raise ValueError(
                            "El servicio alcanzó su límite de traducciones."
                        )

                else:
                    traducido = texto

                limpio = traducido.lower()
                limpio = re.sub(r"<[^>]+>", " ", limpio)
                limpio = re.sub(r"[^a-z\s]", " ", limpio)
                limpio = re.sub(r"\s+", " ", limpio).strip()

                if not limpio:
                    st.warning("Ingresa una reseña válida.")
                    st.stop()

                sentimiento = modelo.predict([limpio])[0]
                probabilidades = modelo.predict_proba([limpio])[0]
                confianza = max(probabilidades) * 100

            st.divider()
            st.subheader("Resultado del análisis")

            if sentimiento == "Positivo":
                st.success("😊 Sentimiento POSITIVO")
                color = "#16a34a"

            elif sentimiento == "Negativo":
                st.error("😞 Sentimiento NEGATIVO")
                color = "#dc2626"

            else:
                st.warning("😐 Sentimiento NEUTRAL")
                color = "#eab308"

            st.metric(
                "Confianza del modelo",
                f"{confianza:.2f}%"
            )

            st.progress(float(confianza / 100))

            st.subheader("Distribución de probabilidades")

            resultados = pd.DataFrame({
                "Sentimiento": modelo.classes_,
                "Probabilidad (%)": probabilidades * 100
            })

            st.bar_chart(
                resultados.set_index("Sentimiento"),
                color=color
            )

            st.dataframe(
                resultados.round(2),
                hide_index=True,
                use_container_width=True
            )

            if idioma == "Español":
                with st.expander("🌐 Ver traducción al inglés"):
                    st.write(traducido)

            st.caption(
                "La predicción es una estimación del modelo "
                "y puede contener errores."
            )

        except Exception as e:
            st.error("No fue posible procesar la reseña.")
            st.write("Tipo de error:", type(e).__name__)
            st.info(
                "Si la traducción no está disponible, "
                "puedes realizar el análisis en inglés."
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
    st.write("**Idiomas:** Español e Inglés")
    st.write("**Traducción:** MyMemory Translator")

    st.info(
        "El modelo fue entrenado y evaluado con reseñas en inglés. "
        "Las reseñas en español se traducen antes del análisis."
    )

st.divider()
st.caption("Proyecto académico | UTH 2026")
