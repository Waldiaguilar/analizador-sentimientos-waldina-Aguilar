
# 💬 Analizador de Sentimientos en la Nube

## Información académica

- **Universidad:** Universidad Tecnológica de Honduras (UTH)
- **Estudiante:** Waldina Aguilar Vásquez
- **Docente:** Ing. Asalia Zavala
- **Asignatura:** Computación en la Nube
- **Modalidad:** Individual
- **Año:** 2026

## Descripción del proyecto

Servicio web de procesamiento de lenguaje natural (NLP)
que permite clasificar automáticamente reseñas de clientes
en sentimientos positivos, negativos y neutrales.

La aplicación permite ingresar comentarios en español e
inglés, visualizar el sentimiento detectado, el porcentaje
de confianza y una gráfica de distribución de probabilidades.

## Enlaces del proyecto

- [Dataset de Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
- [Entrenamiento en Google Colab](https://colab.research.google.com/drive/1TTfP5EmVdB_XvqLk1t1awdljt-i3Y_SR?usp=sharing)
- [Repositorio de GitHub](https://github.com/Waldiaguilar/analizador-sentimientos-waldina-Aguilar)
- [Aplicación en Streamlit](https://sentimientos-waldina-uth.streamlit.app/)

## Tecnologías utilizadas

- Python
- Kaggle
- Google Colab
- Scikit-Learn
- TF-IDF
- Logistic Regression
- Joblib
- Pandas
- GitHub
- Streamlit
- Deep Translator - MyMemory

## Entrenamiento del modelo

Después de realizar la limpieza del conjunto de datos,
se obtuvieron 393,013 registros disponibles.

Se seleccionó una muestra balanceada de 15,000 reseñas:

| Sentimiento | Registros |
|---|---:|
| Positivo | 5,000 |
| Negativo | 5,000 |
| Neutral | 5,000 |
| Total | 15,000 |

El conjunto de datos se dividió de la siguiente manera:

- Entrenamiento: 80% (12,000 registros).
- Prueba: 20% (3,000 registros).

## Resultados de evaluación

- Exactitud general: 69.23%.
- Predicciones correctas: 2,077 de 3,000.
- F1-score promedio: 0.69.

El modelo presentó un mejor desempeño en las reseñas
positivas y una mayor dificultad en las neutrales.

### Matriz de confusión y métricas

![Evaluación en Google Colab](metricas_colab.png)

## Pruebas de funcionamiento

Se realizaron tres pruebas en español desde la aplicación
desplegada en Streamlit.

| Prueba | Resultado | Confianza |
|---|---|---:|
| Positiva | Positivo | 97.27% |
| Negativa | Negativo | 97.86% |
| Neutral | Neutral | 92.46% |

### Prueba positiva

![Sentimiento positivo](prueba_positiva.png)

### Prueba negativa

![Sentimiento negativo](prueba_negativa.png)

### Prueba neutral

![Sentimiento neutral](prueba_neutral.png)

## Funcionalidad adicional

Se incorporó un servicio de traducción mediante MyMemory,
permitiendo analizar reseñas en español sin modificar
el modelo entrenado originalmente en inglés.

La traducción depende de un servicio externo y está
sujeta a sus límites de uso.

La confianza de cada predicción no equivale a la
exactitud general del modelo.

## Conclusión

El desarrollo de este proyecto permitió aplicar los
conocimientos adquiridos en Computación en la Nube,
integrando herramientas de aprendizaje automático,
control de versiones y despliegue de aplicaciones web.

Las tres pruebas realizadas en Streamlit demostraron
el funcionamiento del servicio y su capacidad para
clasificar comentarios en las categorías establecidas.

---

Proyecto académico - UTH 2026.
