# Entrenamiento de Mask R-CNN para Detección de Lomo de Libros

Este proyecto contiene el código y los pasos necesarios para entrenar un modelo de `Mask R-CNN` con PyTorch para la segmentación de instancias de lomos de libros en imágenes. El modelo se entrena utilizando un dataset en formato COCO y se proporcionan scripts para la preparación del entorno, el entrenamiento y la inferencia.

## Tabla de Contenidos
1. [Descripción del Proyecto](#descripción-del-proyecto)
2. [Estructura del Repositorio](#estructura-del-repositorio)
3. [Requisitos Previos](#requisitos-previos)
4. [Instalación y Configuración del Entorno](#instalación-y-configuración-del-entorno)
5. [Uso](#uso)
    - [Descarga del Dataset](#1-descarga-del-dataset)
    - [Entrenamiento del Modelo](#2-entrenamiento-del-modelo)
    - [Selección del Mejor Modelo](#3-selección-del-mejor-modelo)
    - [Inferencia y Visualización](#4-inferencia-y-visualización)
6. [Resumen del Código](#resumen-del-código)

## Descripción del Proyecto

El objetivo de este proyecto es entrenar una red neuronal de segmentación de instancias para identificar y delinear lomos de libros en imágenes. Se utiliza la arquitectura **Mask R-CNN** con un backbone ResNet-50 FPN, pre-entrenado en el dataset COCO, y se realiza un fine-tuning sobre un dataset específico de lomos de libros obtenido de Roboflow.

El notebook `entrenamiento_mask_r_cnn.ipynb` guía a través de todo el proceso:
- Carga y preparación de los datos.
- Definición y modificación del modelo.
- Bucle de entrenamiento y evaluación.
- Script para encontrar la mejor época de entrenamiento.
- Inferencia con el modelo entrenado para visualizar los resultados.

## Estructura del Repositorio
```
/
├── book_spine_detection.v2i.coco/    # Directorio del dataset (creado tras la descarga)
│   ├── train/
│   ├── valid/
│   └── test/
├── vision/                           # Clon del repositorio de torchvision
├── entrenamiento_mask_r_cnn.ipynb    # Notebook principal con el código de entrenamiento
├── engine.py                         # Scripts de utilidad para el entrenamiento
├── utils.py                          # ...
├── transforms.py                     # ...
├── coco_eval.py                      # ...
├── coco_utils.py                     # ...
├── salida.txt                        # Archivo de log con las métricas de cada época
├── model_epoch_XX.pth                # Pesos del modelo guardados tras el entrenamiento
└── README.md                         # Este archivo
```

## Requisitos Previos

Antes de empezar, asegúrate de tener instalado lo siguiente en tu sistema:
- **NVIDIA GPU** con soporte para CUDA.
- **Controladores NVIDIA** actualizados.
- **CUDA Toolkit**: Se recomienda la versión 12.1 o compatible con la versión de PyTorch a instalar.
- **cuDNN**: La librería de NVIDIA para acelerar redes neuronales profundas.
- **Miniconda** o **Anaconda**: Para la gestión de entornos virtuales.

## Instalación y Configuración del Entorno

Sigue estos pasos desde una terminal para configurar el entorno de trabajo.

**1. Crear y activar el entorno Conda:**
Se creará un entorno llamado `pytorch-env` con Python 3.10.

```bash
conda create --name pytorch-env python=3.10 -y
conda activate pytorch-env
```

**2. Instalar PyTorch con soporte para CUDA:**
Este comando instala PyTorch, Torchvision y Torchaudio compilados para la versión 12.1 de CUDA. Asegúrate de que tu versión de CUDA es compatible.

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**3. Instalar las dependencias adicionales:**
Estas son las librerías necesarias para el procesamiento de datos, visualización y el entrenamiento.

```bash
pip install jupyter matplotlib pandas pillow tqdm tabulate opencv-python pycocotools
```

**4. Clonar el repositorio de `vision` para obtener los scripts de utilidad:**
El entrenamiento de modelos de detección en PyTorch depende de ciertos archivos de utilidad que no se instalan con la librería. Es necesario clonar el repositorio oficial y copiarlos al directorio raíz del proyecto.

```bash
# Clona el repositorio
git clone https://github.com/pytorch/vision.git

# Copia los archivos necesarios (ejemplo para Windows)
cd vision
copy references\detection\utils.py ..\
copy references\detection\transforms.py ..\
copy references\detection\coco_eval.py ..\
copy references\detection\engine.py ..\
copy references\detection\coco_utils.py ..\
cd ..
```

## Uso

### 1. Descarga del Dataset

- Ve a la página del dataset en Roboflow: [Book Spine Detection Dataset](https://universe.roboflow.com/koteitan/book-spine-detection-2cci9/dataset/2).
- Descarga el dataset en formato **COCO JSON**.
- Descomprime el archivo `.zip` en el directorio raíz de tu proyecto. La estructura de carpetas debe quedar como se muestra en la sección [Estructura del Repositorio](#estructura-del-repositorio).

### 2. Entrenamiento del Modelo

- Abre el notebook `entrenamiento_mask_r_cnn.ipynb` en Jupyter.
- Asegúrate de seleccionar el kernel correspondiente al entorno `pytorch-env`.
- Ejecuta todas las celdas en orden. El entrenamiento comenzará y los logs se mostrarán en la salida de la celda. Si quieres guardar los logs en un archivo, puedes redirigir la salida de la celda a un fichero como `salida.txt`.
- El modelo se guardará al final de cada época con el nombre `model_epoch_{numero_de_epoca}.pth`.

### 3. Selección del Mejor Modelo

Una vez finalizado el entrenamiento, el notebook contiene una celda que analiza el archivo `salida.txt`. Este script busca la época que obtuvo el mejor **Average Precision (AP) para segmentación (segm)**.

- Asegúrate de que `LOG_FILE_PATH` apunte a tu archivo de logs.
- Ejecuta la celda para ver la mejor época y el archivo de pesos recomendado.

### 4. Inferencia y Visualización

La última parte del notebook muestra cómo cargar los pesos del mejor modelo y realizar una predicción sobre una imagen de validación.

- Modifica la ruta del modelo (`model_epoch_30.pth` en el ejemplo) para cargar los pesos de tu mejor época.
- Cambia la ruta de la imagen (`img_path`) si deseas probar con otra.
- Ejecuta la celda para ver la imagen con las máscaras de segmentación, las cajas delimitadoras y las etiquetas predichas.

## Resumen del Código

El notebook `entrenamiento_mask_r_cnn.ipynb` está dividido en las siguientes secciones clave:

1.  **Importaciones y Configuración Inicial**: Se importa las librerías necesarias y se configura el dispositivo (CUDA o CPU).
2.  **Dataset Personalizado (`CocoSegmentationDataset`)**: Una clase que hereda de `torch.utils.data.Dataset` para cargar imágenes y anotaciones en formato COCO.
3.  **DataLoaders**: Se crean los cargadores de datos para los conjuntos de entrenamiento y validación.
4.  **Visualización de Muestras**: Un bloque de código para visualizar una muestra de imágenes del dataset con sus máscaras y etiquetas.
5.  **Definición del Modelo**: Se carga un modelo `maskrcnn_resnet50_fpn` pre-entrenado y se reemplazan las cabezas de clasificación y de máscara para que coincidan con el número de clases del nuestro dataset.
6.  **Optimizador**: Se define el optimizador (SGD) que se usará para actualizar los pesos del modelo.
7.  **Bucle de Entrenamiento**: Utiliza la función `train_one_epoch` del script `engine.py` para entrenar el modelo durante un número definido de épocas. Después de cada época, se evalúa el rendimiento con `evaluate`.
8.  **Análisis de Resultados**: Script para parsear el log y encontrar el modelo con la mejor métrica de segmentación.
9.  **Inferencia**: Código para cargar un modelo entrenado y visualizar sus predicciones en una imagen de muestra.