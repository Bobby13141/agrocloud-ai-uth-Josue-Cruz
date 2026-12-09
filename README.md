# 🌱 AgroCloud AI - Diagnóstico Inteligente de Cultivos

Servicio web de Inteligencia Artificial desarrollado y desplegado en la nube para la detección automatizada de enfermedades foliares en cultivos de tomate mediante Visión por Computadora (CNN), proporcionando protocolos inmediatos de manejo agronómico.

**Enlace de la aplicación desplegada en producción:**
👉 [Abrir AgroCloud AI en Streamlit Cloud](https://agrocloud-ai-uth-josue-cruz-45zzove34x4yn7hwttwseu.streamlit.app)

---

## Arquitectura del Proyecto en la Nube
* **Dataset:** PlantVillage Dataset (4 clases: Hoja Sana, Tizón Temprano, Tizón Tardío y Mancha Bacteriana).
* **Entrenamiento:** Red Neuronal Convolucional (CNN) en TensorFlow/Keras ejecutada en Google Colab con aceleración GPU T4 (`notebook_examen.ipynb`).
* **Control de Versiones:** Repositorio público en GitHub.
* **Despliegue Continuo:** Streamlit Community Cloud.

## Estructura del Repositorio
* `app.py`: Interfaz web interactiva, inferencia en tiempo real y motor de protocolos agronómicos.
* `notebook_examen.ipynb`: Cuaderno de Jupyter ejecutado con preprocesamiento (80/20), entrenamiento, métricas de evaluación (Accuracy, matriz de confusión) y exportación.
* `modelo.keras`: Modelo CNN entrenado y exportado.
* `clases.json`: Mapeo de índices y etiquetas de clasificación.
* `requirements.txt`: Dependencias necesarias para el entorno de producción en Streamlit.

---

**Asignatura:** Computación en la Nube — Universidad Tecnológica de Honduras (UTH)  
**Docente:** Ing. Asalia Zavala  
**Estudiante:** Josué Miguel Cruz Juánez
