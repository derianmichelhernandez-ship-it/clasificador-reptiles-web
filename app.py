import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import streamlit as st
import onnxruntime as ort
from PIL import Image, ImageFile, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = True

BASE_DIR = Path(__file__).resolve().parent

REPTILE_META = {
    "Chameleon": {"es": "Camaleón", "emoji": "🦎", "desc": "Reptil arborícola famoso por su capacidad de camuflaje, ojos independientes y lengua prensil."},
    "Crocodile": {"es": "Cocodrilo", "emoji": "🐊", "desc": "Gran reptil semiacuático de piel acorazada y poderosa mandíbula."},
    "Frog": {"es": "Rana", "emoji": "🐸", "desc": "Anfibio sin cola con piel lisa o húmeda y patas traseras adaptadas para el salto."},
    "Gecko": {"es": "Geco", "emoji": "🦎", "desc": "Lagarto pequeño de hábitos mayormente nocturnos con almohadillas adhesivas en sus dedos."},
    "Iguana": {"es": "Iguana", "emoji": "🦎", "desc": "Lagarto herbívoro de gran tamaño con papada pronunciada y cresta dorsal de espinas."},
    "Kumodo Dragon": {"es": "Dragón de Komodo", "emoji": "🐉", "desc": "El lagarto vivo más grande del planeta, nativo de islas de Indonesia."},
    "Salamander": {"es": "Salamandra", "emoji": "🦎", "desc": "Anfibio de cuerpo alargado y cola larga, con piel húmeda que suele habitar zonas frescas."},
    "Snake": {"es": "Serpiente", "emoji": "🐍", "desc": "Reptil de cuerpo cilíndrico y alargado, carente de extremidades, cubierto de escamas."},
    "Tuatara": {"es": "Tuátara", "emoji": "🦕", "desc": "Reptil endémico de Nueva Zelanda, único representante vivo del orden Rhynchocephalia."},
    "Turtle": {"es": "Tortuga", "emoji": "🐢", "desc": "Reptil caracterizado por un caparazón óseo protector que cubre su torso."},
}

st.set_page_config(
    page_title="Clasificador de Reptiles (CNN + ONNX)",
    page_icon="🦎",
    layout="centered",
)

st.title("🦎 Clasificador de Reptiles con Inteligencia Artificial")
st.write(
    "Aplicación web con **Streamlit** y **ONNX Runtime** que clasifica imágenes entre **10 especies de reptiles y anfibios** "
    "utilizando una Red Neuronal Convolucional (**ResNet-18**) entrenada y exportada a formato **ONNX**."
)


@st.cache_resource
def cargar_modelo():
    return ort.InferenceSession(
        str(BASE_DIR / "modelo_cnn.onnx"),
        providers=["CPUExecutionProvider"],
    )


@st.cache_data
def cargar_metadatos():
    with open(BASE_DIR / "class_names.json", encoding="utf-8") as archivo:
        clases = json.load(archivo)
    with open(BASE_DIR / "model_contract.json", encoding="utf-8") as archivo:
        contrato = json.load(archivo)
    if contrato["clases"] != clases:
        raise ValueError("El orden de clases no coincide con el contrato del modelo.")
    return clases, contrato


try:
    session = cargar_modelo()
    class_names, contrato = cargar_metadatos()
    entrada_info = session.get_inputs()[0]
    salida_info = session.get_outputs()[0]
    expected_h, expected_w = contrato["input_shape"][1], contrato["input_shape"][2]
    if list(entrada_info.shape[1:]) != [expected_h, expected_w, 3] or salida_info.shape[-1] != len(class_names):
        raise ValueError("La forma del modelo ONNX es incompatible con el contrato.")
except Exception as exc:
    st.error(f"No se pudo cargar el modelo o sus metadatos: {exc}")
    st.stop()


with st.sidebar:
    st.header("Información del Modelo")
    st.markdown(f"- **Arquitectura:** `{contrato.get('modelo_origen', 'CNN')}`")
    st.markdown(f"- **Formato:** ONNX Runtime (CPU)")
    st.markdown(f"- **Entrada:** `{expected_h} × {expected_w} RGB (float32 / 255)`")
    st.markdown(f"- **Clases ({len(class_names)}):**")
    for c in class_names:
        info = REPTILE_META.get(c, {"es": c, "emoji": "•"})
        st.markdown(f"  {info['emoji']} {info['es']} (`{c}`)")


def predecir(imagen: Image.Image):
    img_resized = imagen.convert("RGB").resize((expected_w, expected_h), Image.BILINEAR)
    x = np.asarray(img_resized, dtype=np.float32)[None, ...] / 255.0
    probs = session.run([salida_info.name], {entrada_info.name: x})[0][0]
    indice = int(np.argmax(probs))
    return indice, float(probs[indice]), probs


tab_archivo, tab_url = st.tabs(["📁 Subir imagen", "🌐 Usar URL de Internet"])

imagen = None

with tab_archivo:
    archivo = st.file_uploader(
        "Selecciona una imagen PNG, JPG o WEBP",
        type=["png", "jpg", "jpeg", "webp"],
    )
    if archivo is not None:
        try:
            imagen = Image.open(archivo)
            imagen.load()
        except (UnidentifiedImageError, OSError, ValueError):
            st.error("El archivo no es una imagen válida.")
            st.stop()

with tab_url:
    url_imagen = st.text_input(
        "Pega el enlace directo a una imagen de reptil",
        placeholder="https://ejemplo.com/camaleon.jpg",
    )
    if url_imagen.strip():
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            resp = requests.get(url_imagen.strip(), headers=headers, timeout=12)
            resp.raise_for_status()
            imagen = Image.open(io.BytesIO(resp.content))
            imagen.load()
        except Exception as exc:
            st.error(f"No se pudo cargar la imagen desde la URL: {exc}")
            st.stop()

if imagen is not None:
    st.image(imagen, caption="Imagen seleccionada", use_container_width=True)

    if st.button("Clasificar", type="primary", use_container_width=True):
        indice, confianza, probabilidades = predecir(imagen)
        clase_en = class_names[indice]
        info = REPTILE_META.get(clase_en, {"es": clase_en, "emoji": "🦎", "desc": ""})

        st.subheader("Resultado")
        st.success(f"{info['emoji']} **Especie predicha:** {info['es']} (`{clase_en}`) — **Confianza:** {confianza:.2%}")
        if info["desc"]:
            st.info(info["desc"])

        if confianza < 0.60:
            st.warning("Confianza inferior al 60 %: interpreta el resultado con cautela.")

        etiquetas_es = [f"{REPTILE_META.get(c, {'es': c})['es']} ({c})" for c in class_names]
        tabla = pd.DataFrame({
            "Especie": etiquetas_es,
            "Probabilidad": probabilidades,
            "Porcentaje": [f"{p:.2%}" for p in probabilidades],
        }).sort_values("Probabilidad", ascending=False)

        st.subheader("Probabilidades por clase")
        st.dataframe(
            tabla[["Especie", "Porcentaje"]],
            hide_index=True,
            use_container_width=True,
        )
        st.bar_chart(tabla.set_index("Especie")["Probabilidad"])
        st.caption("La confianza softmax indica la probabilidad relativa asignada por el modelo y no garantiza acierto absoluto.")
