import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="AgroCloud AI - Diagnóstico de Cultivos",
    page_icon="🌱",
    layout="centered"
)

@st.cache_resource
def cargar_recursos():
    modelo = tf.keras.models.load_model("modelo.keras", compile=False)
    with open("clases.json", "r", encoding="utf-8") as f:
        clases = json.load(f)
    return modelo, clases

modelo, clases = cargar_recursos()

PROTOCOLOS = {
    "Tomato___healthy": {
        "nombre": "Hoja Sana (Cultivo Saludable)",
        "urgencia": "BAJA (Sin riesgo)",
        "color": "success",
        "diagnostico": "El tejido foliar presenta coloración uniforme y ausencia de lesiones fúngicas o bacterianas.",
        "tratamiento": "No se requiere aplicación de agroquímicos. Mantener esquema regular de riego y fertilización balanceada (NPK).",
        "prevencion": "Realizar monitoreo visual semanal, asegurar buena ventilación entre surcos y desinfectar herramientas de poda."
    },
    "Tomato___Early_blight": {
        "nombre": "Tizón Temprano (Alternaria solani)",
        "urgencia": "MEDIA-ALTA (Acción en 24-48 horas)",
        "color": "warning",
        "diagnostico": "Presencia de manchas oscuras con anillos concéntricos característicos en hojas inferiores y medias.",
        "tratamiento": "Podar y retirar las hojas afectadas fuera del lote. Aplicar fungicidas de contacto o sistémicos (ej. Mancozeb, Clorotalonil o Azoxistrobina) según dosis técnica.",
        "prevencion": "Evitar el riego por aspersión que moje el follaje, aplicar acolchado (mulch) en el suelo y practicar rotación de cultivos."
    },
    "Tomato___Late_blight": {
        "nombre": "Tizón Tardío (Phytophthora infestans)",
        "urgencia": "CRÍTICA (Acción inmediata)",
        "color": "error",
        "diagnostico": "Lesiones acuosas irregulares de aspecto verde oscuro a marrón que avanzan rápidamente con alta humedad.",
        "tratamiento": "Aislar el foco de infección inmediatamente. Aplicar fungicidas específicos contra oomicetos (ej. Cimoxanil + Mancozeb o Metalaxil) y eliminar plantas severamente comprometidas.",
        "prevencion": "Mejorar el drenaje del terreno, evitar exceso de nitrógeno, monitorear alertas climáticas de alta humedad y usar variedades tolerantes."
    },
    "Tomato___Bacterial_spot": {
        "nombre": "Mancha Bacteriana (Xanthomonas spp.)",
        "urgencia": "ALTA (Acción en menos de 24 horas)",
        "color": "warning",
        "diagnostico": "Pequeñas lesiones necróticas oscuras rodeadas de un halo amarillento en hojas y tallos jóvenes.",
        "tratamiento": "Aplicar bactericidas a base de hidróxido de cobre u oxicloruro de cobre combinado con Mancozeb para frenar la diseminación.",
        "prevencion": "Utilizar semilla certificada libre de patógenos, evitar manipular las plantas cuando el follaje esté húmedo y desinfectar tutores."
    }
}

st.title("🌱 AgroCloud AI")
st.subheader("Sistema Inteligente de Diagnóstico Fitosanitario en la Nube")
st.write("Sube una fotografía clara de la hoja del cultivo (tomate) para identificar su estado fitosanitario y obtener un protocolo de acción inmediato.")

archivo = st.file_uploader("Selecciona o arrastra la imagen de la hoja (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

if archivo is not None:
    imagen = Image.open(archivo).convert("RGB")
    st.image(imagen, caption="Imagen cargada para análisis", use_container_width=True)

    if st.button("Analizar Hoja", type="primary", use_container_width=True):
        with st.spinner("Procesando imagen con Red Neuronal Convolucional..."):
            img_redimensionada = imagen.resize((128, 128))
            img_array = np.array(img_redimensionada, dtype=np.float32) / 255.0
            img_batch = np.expand_dims(img_array, axis=0)

            predicciones = modelo.predict(img_batch, verbose=0)[0]
            indice_pred = int(np.argmax(predicciones))
            confianza = float(np.max(predicciones)) * 100
            etiqueta_clase = clases[str(indice_pred)]
            info = PROTOCOLOS[etiqueta_clase]

        st.divider()
        st.markdown(f"### Resultado del Diagnóstico: **{info['nombre']}**")
        st.metric(label="Confianza del Modelo", value=f"{confianza:.2f}%")

        if info["color"] == "success":
            st.success(f"**Nivel de Urgencia:** {info['urgencia']}")
        elif info["color"] == "warning":
            st.warning(f"**Nivel de Urgencia:** {info['urgencia']}")
        else:
            st.error(f"**Nivel de Urgencia:** {info['urgencia']}")

        st.markdown("#### Protocolo de Acción Agronómica")
        st.write(f"**Observación técnica:** {info['diagnostico']}")
        st.write(f"**Tratamiento recomendado:** {info['tratamiento']}")
        st.write(f"**Medidas de prevención:** {info['prevencion']}")

        with st.expander("Ver distribución de probabilidades por clase"):
            for idx_str, nombre_clase in clases.items():
                prob = float(predicciones[int(idx_str)]) * 100
                st.write(f"- {PROTOCOLOS[nombre_clase]['nombre']}: **{prob:.2f}%**")
