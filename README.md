# Deteccion de Neumonia con CNN

Clasificacion de rayos X de torax (NORMAL vs PNEUMONIA) usando una red neuronal convolucional.

## Dataset
- 5,856 imagenes de rayos X pediatricos
- 2 clases: NORMAL y PNEUMONIA
- Fuente: Kaggle - Chest X-Ray Images
- Division: 60% train / 20% validacion / 20% test

## Estructura
```
data/
  raw/chest_xray/       # Dataset original
  processed/            # Datos reorganizados (60/20/20)
    train/
    cv/
    test/
models/                 # Modelos entrenados (.keras)
results/plots/          # Visualizaciones
scripts/
  config.py             # Configuracion central
  01_eda.py             # EDA + reorganizacion de datos
  02_train.py           # Entrenamiento del modelo
  03_evaluate.py        # Evaluacion final
  04_predict.py         # Prediccion individual + Grad-CAM
```

## Datos y Modelos (No incluidos en el repositorio)

Las carpetas `data/`, `models/` y `results/` están excluidas del repositorio por su tamaño.

### Obtener el Dataset
1. Descargar de [Kaggle - Chest X-Ray Images](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
2. Extraer en `data/raw/chest_xray/`
3. Ejecutar `01_eda.py` para reorganizar en la estructura 60/20/20

### Modelos Entrenados
Los modelos se generan automáticamente al ejecutar `02_train.py` y se guardan en `models/`.

## Instalacion
```bash
pip install -r requirements.txt
```

## Uso
Ejecutar en orden:
```bash
cd scripts
python 01_eda.py        # Analisis exploratorio + reorganiza datos
python 02_train.py      # Entrena el modelo
python 03_evaluate.py   # Evalua con J_train, J_cv, J_test
python 04_predict.py <ruta_imagen>  # Prediccion individual
```

### Prediccion Individual
```bash
python 04_predict.py ../data/processed/test/PNEUMONIA/ejemplo.jpeg
```
Genera imagen con Grad-CAM mostrando las zonas de atencion del modelo.

## Modelo
CNN de 3 bloques convolucionales:
- Conv2D (32, 64, 128 filtros) + MaxPooling + BatchNormalization
- Dense (256) + Dropout (50%)
- Salida: Sigmoid (clasificacion binaria)

**Tamano imagen**: 224x224 RGB

## Resultados

### Funciones de Costo
| Metrica | Valor |
|---------|-------|
| J_train | 0.1883 |
| J_cv    | 0.2007 |
| J_test  | 0.1943 |
| Diferencia J_cv - J_train | 0.0124 |

### Metricas de Clasificacion (Test)
| Clase | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| NORMAL | 0.8059 | 0.9403 | 0.8679 | 318 |
| PNEUMONIA | 0.9763 | 0.9159 | 0.9451 | 856 |
| **Accuracy** | | | **0.9225** | 1174 |

### Diagnostico
- Sin overfitting (J_cv - J_train = 0.012)
- Generaliza correctamente a datos no vistos

### Interpretabilidad (Grad-CAM)
El modelo identifica correctamente las zonas pulmonares para tomar decisiones.

![Grad-CAM](results/plots/prediccion_gradcam.png)

## Caracteristicas
- Division 60/20/20 (train/cv/test)
- Class weights para desbalanceo
- Data augmentation
- Early stopping + ReduceLROnPlateau
- Grad-CAM para interpretabilidad

## Nota
Proyecto educativo. No usar para diagnostico medico real.