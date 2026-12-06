# Detección de Tumores Cerebrales en Resonancias Magnéticas (MRI)

**Universidad de Guayaquil**  
Facultad de Ciencias Matemáticas y Físicas · Ciencia de Datos e Inteligencia Artificial  
**Asignatura:** Aprendizaje Profundo y Reforzado · **Curso:** CDDEIA-ELMA-6-1 · **Grupo 3**  
**Docente:** Ing. Miguel Botto Tobar, MSc.

### Integrantes
* Bailón Vera, Guadalupe Elizabeth
* Mejía Nazareno, Jean Carlos
* Padilla Marmolejo, Juan Irwin
* Rodríguez Bautista, Juren David

---

## 1. Descripción del proyecto

Este repositorio presenta el análisis exploratorio, la réplica controlada del estudio base y una propuesta experimental mejorada para la clasificación multiclase de resonancias magnéticas cerebrales en cuatro categorías: **glioma**, **meningioma**, **tumor de hipófisis (`pituitary`)** y **sin tumor (`notumor`)**.

Frente al código original publicado en Zenodo (CNN desde cero vs. VGG16 con ajuste fino básico y validación sobre `Testing`), nuestra versión mejorada incorpora:
1. **Recorte automático del cráneo (ROI cerebral):** elimina márgenes negros asimétricos detectados en el EDA para evitar correlaciones espurias por encuadre o brillo.
2. **Preprocesamiento oficial por arquitectura (`preprocess_input`):** reemplaza la normalización simple `/ 255.0` por el escalado nativo de cada backbone.
3. **Data Augmentation orientado a MRI:** volteo horizontal, rotación suave, zoom, traslación, contraste y brillo para mejorar la generalización en resonancias externas.
4. **Arquitectura de cabeza moderna:** reemplazo de `Flatten` por `GlobalAveragePooling2D`, `BatchNormalization` y `Dropout(0.4)`.
5. **Entrenamiento en dos fases y partición estratificada limpia:** 85 % entrenamiento / 15 % validación estratificada sobre `Training` (reservando `Testing` únicamente para la evaluación final), entrenando primero la cabeza (`lr = 1e-3`) y luego aplicando ajuste fino selectivo con `ReduceLROnPlateau` y `EarlyStopping`.
6. **Experimentación sistemática:** comparación entre **VGG16 mejorado**, **DenseNet121** y **EfficientNetB0**, seguida de un barrido de tasas de aprendizaje (`3e-4`, `5e-5`) y optimizadores (`Adam` vs. `AdamW`) sobre el mejor backbone.
7. **Aplicación web interactiva (`app.py`):** interfaz en Streamlit con recorte ROI automático y *Test-Time Augmentation* (TTA) para inferencia estable en CPU.

---

## 2. Estructura del repositorio

```text
grupo3-tumores-cerebrales-mejorado/
├── .gitattributes                      # Configuración de Git LFS para archivos .keras
├── .gitignore                          # Exclusión de dataset, entornos virtuales y temporales
├── README.md                           # Documentación técnica y guía de ejecución
├── requirements.txt                    # Dependencias del proyecto
├── 01_eda.ipynb                        # Análisis exploratorio (balance, resoluciones, MD5, intensidades)
├── 02_replica_cnn_vgg16.ipynb          # Réplica fiel del estudio base (CNN vs. VGG16)
├── 03_nuestra_version_mejorada.ipynb   # Experimentación de backbones, tasas, optimizadores y exportación
├── app.py                              # Aplicación web en Streamlit para inferencia académica
├── eda_dimensiones.png                 # Dispersión de resoluciones originales
├── eda_distribucion_clases.png         # Distribución por clase y partición
├── eda_intensidades.png                # Histograma de intensidades de píxeles
├── eda_muestras_clases.png             # Mosaico de muestras originales por clase
├── app_modelo/
│   ├── modelo_campeon.keras            # Modelo ganador exportado (gestionado con Git LFS)
│   └── modelo_campeon_meta.json        # Metadatos (backbone, tamaño, métricas y preprocesamiento)
└── results/                            # Gráficas, índices estratificados y tablas CSV/JSON
```

---

## 3. Datos y reproducibilidad

* **Fuente original:** Registro público en Zenodo, DOI [`10.5281/zenodo.15704589`](https://zenodo.org/records/15704589) (licencia CC BY 4.0). Contiene 6.833 imágenes válidas (5.712 en `Training` y 1.121 en `Testing`).
* **Espejo público en Kaggle:** [`jurenhino/dataset-mri-brain-tumor-b4-eda`](https://www.kaggle.com/datasets/jurenhino/dataset-mri-brain-tumor-b4-eda).

Para reproducir los cuadernos en entorno local:
1. Descarga `Dataset MRI Brain Tumor.zip` desde Zenodo (o usa el espejo de Kaggle).
2. Descomprime las carpetas `Training/` y `Testing/` dentro de una carpeta `data/` en la raíz del repositorio.
3. Los cuadernos detectan automáticamente la ubicación del dataset tanto en entorno local como en Kaggle.

---

## 4. Instalación y descarga del modelo (Git LFS)

El modelo entrenado (`app_modelo/modelo_campeon.keras`) está almacenado mediante **Git LFS**. Para clonar el proyecto y preparar el entorno en cualquier computadora:

1. **Clonar el repositorio y descargar los archivos LFS:**
   ```bash
   git lfs install
   git clone https://github.com/ItsJuren/grupo3-tumores-cerebrales-mejorado.git
   cd grupo3-tumores-cerebrales-mejorado
   git lfs pull
   ```

2. **Crear y activar un entorno virtual (recomendado):**
   * **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   * **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instalar las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 5. Guía paso a paso para ejecutar y usar la aplicación web (`app.py`)

La aplicación está configurada para ejecutar inferencia en **CPU** (`CUDA_VISIBLE_DEVICES = "-1"`), por lo que funciona en cualquier computadora sin necesidad de GPU.

### Cómo iniciarla localmente
1. Con el entorno virtual activado y ubicado en la raíz del repositorio, ejecuta:
   ```bash
   streamlit run app.py
   ```
2. La interfaz se abrirá automáticamente en el navegador en `http://localhost:8501`.
3. Para detener el servidor, presiona **`Ctrl + C`** en la terminal.

### Cómo usarla
1. Haz clic en **Browse files** (o arrastra una imagen `.jpg`, `.jpeg`, `.png` o `.webp` de una resonancia magnética cerebral).
2. La aplicación aplicará automáticamente el **recorte del cráneo (ROI)** y mostrará lado a lado la imagen original y la región recortada.
3. Internamente ejecuta inferencia con **Test-Time Augmentation (TTA)** promediando la predicción de la imagen original y su reflejo horizontal.
4. En pantalla verás la **clase predicha**, el **porcentaje de confianza** y la barra de probabilidades para las cuatro categorías. Si la confianza máxima es inferior al 60 %, la interfaz advertirá que el resultado es *no concluyente*.

---

## 6. Aviso académico

Este proyecto y su aplicación web tienen **fines estrictamente académicos y de demostración**. No constituyen un dispositivo médico ni sustituyen el criterio o diagnóstico de un especialista en radiología o neurología.