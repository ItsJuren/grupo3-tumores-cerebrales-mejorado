# Aplicacion web en Streamlit para clasificacion de tumores cerebrales en MRI:
import os
import json
from pathlib import Path

# Inferencia estable en CPU para compatibilidad en cualquier equipo o servidor:
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications import vgg16, densenet, efficientnet

# Configuracion inicial de pagina:
st.set_page_config(page_title="Clasificador MRI - Grupo 3", layout="centered")

DIR_MODELO = Path("app_modelo")
RUTA_MODELO = DIR_MODELO / "modelo_campeon.keras"
RUTA_META = DIR_MODELO / "modelo_campeon_meta.json"

NOMBRES_ES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "Sin tumor",
    "pituitary": "Tumor de hipofisis"
}

PREPROCESADORES = {
    "vgg16": vgg16.preprocess_input,
    "densenet121": densenet.preprocess_input,
    "efficientnetb0": efficientnet.preprocess_input
}

# Recorte inteligente al contorno cerebral (identico al usado en entrenamiento):
def recortar_cerebro(img_rgb, margen=4):
    gris = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)
    _, thresh = cv2.threshold(gris, 25, 255, cv2.THRESH_BINARY)
    thresh = cv2.erode(thresh, None, iterations=2)
    thresh = cv2.dilate(thresh, None, iterations=2)

    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return img_rgb

    mayor = max(contornos, key=cv2.contourArea)
    area_img = img_rgb.shape[0] * img_rgb.shape[1]
    if cv2.contourArea(mayor) < 0.08 * area_img:
        return img_rgb

    x, y, w, h = cv2.boundingRect(mayor)
    x1 = max(0, x - margen)
    y1 = max(0, y - margen)
    x2 = min(img_rgb.shape[1], x + w + margen)
    y2 = min(img_rgb.shape[0], y + h + margen)
    recorte = img_rgb[y1:y2, x1:x2]
    if recorte.size == 0:
        return img_rgb
    return recorte

# Carga en cache del modelo y sus metadatos:
# Compatibilidad para modelos guardados en versiones mas recientes de Keras:
@classmethod
def _compat_from_config(cls, config):
    cfg = dict(config)
    cfg.pop("input_axes", None)
    cfg.pop("output_axes", None)
    return cls(**cfg)

tf.keras.initializers.Initializer.from_config = _compat_from_config

# Carga en cache del modelo y sus metadatos:
@st.cache_resource
def cargar_modelo_y_meta():
    with open(RUTA_META, "r", encoding="utf-8") as f:
        meta = json.load(f)
    modelo = tf.keras.models.load_model(RUTA_MODELO, compile=False)
    return modelo, meta

# Compatibilidad general para modelos guardados en versiones mas recientes de Keras:
@classmethod
def _compat_init_from_config(cls, config):
    cfg = dict(config)
    for k in ("input_axes", "output_axes"):
        cfg.pop(k, None)
    return cls(**cfg)

@classmethod
def _compat_layer_from_config(cls, config):
    cfg = dict(config)
    for k in ("renorm", "renorm_clipping", "renorm_momentum", "quantization_config"):
        cfg.pop(k, None)
    return cls(**cfg)

tf.keras.initializers.Initializer.from_config = _compat_init_from_config
tf.keras.layers.Layer.from_config = _compat_layer_from_config

# Inferencia con Test-Time Augmentation ligero (original + volteo horizontal):
def predecir_con_tta(modelo, img_rgb, meta):
    image_size = meta["image_size"]
    prep_fn = PREPROCESADORES[meta["backbone"]]

    if meta.get("usar_recorte_roi", True):
        img_proc = recortar_cerebro(img_rgb)
    else:
        img_proc = img_rgb

    img_res = cv2.resize(img_proc, (image_size, image_size), interpolation=cv2.INTER_AREA)
    img_flip = cv2.flip(img_res, 1)

    lote = np.stack([img_res, img_flip], axis=0).astype(np.float32)
    lote = prep_fn(lote)

    probs_lote = modelo.predict(lote, verbose=0)
    probs = np.mean(probs_lote, axis=0)
    return probs, img_proc

# Interfaz principal:
st.title("Deteccion de tumores cerebrales en MRI")

if not RUTA_MODELO.exists() or not RUTA_META.exists():
    st.error("No se encontro 'app_modelo/modelo_campeon.keras' o 'modelo_campeon_meta.json'. Ejecuta primero 03_nuestra_version_mejorada.ipynb.")
    st.stop()

modelo, meta = cargar_modelo_y_meta()
st.caption(
    f"Grupo 3 · Modelo campeon: {meta['experimento']} ({meta['backbone']}) · "
    f"Accuracy Testing: {meta['acc_test']*100:.2f}% · Uso academico"
)

archivo = st.file_uploader("Sube una resonancia magnetica (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])

if archivo is not None:
    imagen_pil = Image.open(archivo).convert("RGB")
    img_rgb = np.array(imagen_pil)

    probs, img_roi = predecir_con_tta(modelo, img_rgb, meta)
    categorias = meta["categorias"]
    idx_max = int(np.argmax(probs))
    confianza = float(probs[idx_max]) * 100.0
    etiqueta_es = NOMBRES_ES.get(categorias[idx_max], categorias[idx_max])

    col1, col2 = st.columns(2)
    with col1:
        st.image(img_rgb, caption="Imagen original", use_container_width=True)
    with col2:
        st.image(img_roi, caption="Recorte automatico del craneo (ROI)", use_container_width=True)

    if confianza < 60.0:
        st.warning(f"Resultado no concluyente (confianza maxima: {confianza:.2f}%). La imagen podria estar fuera de distribucion.")
    else:
        st.subheader(f"Prediccion: {etiqueta_es} ({confianza:.2f}%)")

    st.write("Distribucion de probabilidades:")
    for cat, p in zip(categorias, probs):
        nombre = NOMBRES_ES.get(cat, cat)
        st.write(f"**{nombre}:** {p*100:.2f}%")
        st.progress(float(np.clip(p, 0.0, 1.0)))

    st.info("Aviso: herramienta de demostracion academica. No sustituye diagnostico medico profesional.")