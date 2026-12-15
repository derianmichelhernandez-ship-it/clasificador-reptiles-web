# Clasificador de Reptiles (CNN + ONNX + Streamlit)

Aplicación web desplegada con **Streamlit** y **ONNX Runtime** que clasifica imágenes entre **10 especies de reptiles y anfibios**:

- `Chameleon` (Camaleón)
- `Crocodile` (Cocodrilo)
- `Frog` (Rana)
- `Gecko` (Geco)
- `Iguana` (Iguana)
- `Kumodo Dragon` (Dragón de Komodo)
- `Salamander` (Salamandra)
- `Snake` (Serpiente)
- `Tuatara` (Tuátara)
- `Turtle` (Tortuga)

## Origen del modelo

- **Entrenamiento:** Red Neuronal Convolucional **ResNet-18** entrenada en PyTorch sobre 17.512 imágenes de reptiles (97.00% de exactitud en el conjunto de prueba de 500 imágenes).
- **Exportación e interoperabilidad:** Modelo exportado a formato estándar **ONNX** (`modelo_cnn.onnx`) con normalización y salida Softmax integradas, validado con `onnx.checker` y `onnxruntime`.
- **Despliegue:** Aplicación web interactiva en **Streamlit Community Cloud**.

## Contrato de inferencia

- Imagen RGB redimensionada a **224 × 224** píxeles.
- Tensor `float32` con forma `(batch, 224, 224, 3)` normalizado dividiendo entre `255.0`.
- Salida: vector de 10 probabilidades (Softmax) en el orden exacto de `class_names.json`.

## Archivos del proyecto

- `app.py`: interfaz web e inferencia con ONNX Runtime.
- `modelo_cnn.onnx`: modelo CNN entrenado y exportado a ONNX.
- `class_names.json`: nombres y orden exacto de las 10 clases.
- `model_contract.json`: especificación del contrato de entrada/salida.
- `requirements.txt`: dependencias ligeras de ejecución.
- `README.md`: documentación del proyecto.

## Ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Despliegue en la nube

Subir estos archivos a la raíz de un repositorio público en GitHub y seleccionar `app.py` como archivo principal en [Streamlit Community Cloud](https://share.streamlit.io/).
