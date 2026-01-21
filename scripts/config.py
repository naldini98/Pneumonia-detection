"""
CONFIGURACION DEL PROYECTO
Todas las rutas y parametros en un solo lugar
"""

from pathlib import Path

# ==================================================
# RUTAS
# ==================================================

BASE_DIR = Path(__file__).parent.parent

# Datos crudos (originales)
DATA_RAW = BASE_DIR / 'data' / 'raw' / 'chest_xray'

# Datos procesados (reorganizados 60/20/20)
DATA_PROCESSED = BASE_DIR / 'data' / 'processed'

# Modelo guardado
MODEL_DIR = BASE_DIR / 'models'

# Resultados y graficos
RESULTS_DIR = BASE_DIR / 'results'

# ==================================================
# PARAMETROS DE IMAGENES
# ==================================================

IMG_SIZE = (150, 150)
CLASSES = ['NORMAL', 'PNEUMONIA']

# ==================================================
# PARAMETROS DE ENTRENAMIENTO
# ==================================================

BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.0001

# ==================================================
# SPLIT DE DATOS
# ==================================================

TRAIN_RATIO = 0.60
CV_RATIO = 0.20
TEST_RATIO = 0.20
SEED = 42
