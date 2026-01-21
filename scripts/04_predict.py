"""
SCRIPT 04: PREDICCION INDIVIDUAL CON GRAD-CAM

Este script:
1. Carga el modelo entrenado
2. Recibe la ruta de una imagen
3. Muestra la prediccion con porcentaje de confianza
4. Genera mapa de calor (Grad-CAM) mostrando que zonas miro el modelo

USO:
  python 04_predict.py ruta/a/imagen.jpeg

EJECUTAR DESPUES de 02_train.py
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import cv2

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from tensorflow import keras

from config import MODEL_DIR, RESULTS_DIR, IMG_SIZE


# ==================================================
# FUNCIONES
# ==================================================

def load_model():
    """Carga el modelo entrenado."""
    # Buscar el modelo guardado
    model_path = MODEL_DIR / 'mejor_modelo.keras'
    
    if not model_path.exists():
        model_path = MODEL_DIR / 'mejor_modelo.h5'
    
    if not model_path.exists():
        print(f"ERROR: No se encontro el modelo")
        print("Ejecuta primero 02_train.py")
        sys.exit(1)
    
    # Cargar modelo
    model = keras.models.load_model(str(model_path), compile=False)
    print(f"Modelo cargado: {model_path.name}")
    
    return model


def load_image(image_path):
    """Carga una imagen desde una ruta local."""
    # Verificar que existe
    if not os.path.exists(image_path):
        print(f"ERROR: No se encontro la imagen: {image_path}")
        sys.exit(1)
    
    # Abrir imagen con PIL
    img = Image.open(image_path)
    
    return img


def preprocess_image(img):
    """Preprocesa la imagen para el modelo."""
    # Convertir a RGB si es escala de grises
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Redimensionar al tamano que espera el modelo
    img = img.resize(IMG_SIZE)
    
    # Convertir a array numpy
    img_array = np.array(img)
    
    # Normalizar valores de 0-255 a 0-1
    img_array = img_array / 255.0
    
    # Agregar dimension de batch (el modelo espera shape: (1, 150, 150, 3))
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def predict(model, img_array):
    """Realiza la prediccion."""
    # Obtener prediccion del modelo (valor entre 0 y 1)
    prediction = model.predict(img_array, verbose=0)
    probability = prediction[0][0]
    
    # Interpretar resultado
    # El modelo devuelve probabilidad de PNEUMONIA
    # Si > 0.5, es PNEUMONIA. Si < 0.5, es NORMAL
    if probability > 0.5:
        clase = "PNEUMONIA"
        confianza = probability * 100
    else:
        clase = "NORMAL"
        confianza = (1 - probability) * 100
    
    return clase, confianza, probability


def get_last_conv_layer_name(model):
    """Encuentra el nombre de la ultima capa convolucional."""
    # Recorrer las capas del modelo de atras hacia adelante
    for layer in reversed(model.layers):
        # Buscar una capa Conv2D
        if 'conv' in layer.name.lower():
            return layer.name
    return None


def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    """
    Genera el mapa de calor Grad-CAM.
    
    Grad-CAM mira la ultima capa convolucional y analiza
    que pixeles tuvieron mas peso para la prediccion.
    """
    # Convertir a tensor
    img_tensor = tf.convert_to_tensor(img_array)
    
    # Obtener la capa convolucional
    last_conv_layer = model.get_layer(last_conv_layer_name)
    
    # Crear un modelo intermedio que devuelve las activaciones de la capa conv
    # Usamos keras.layers.Input para definir explicitamente la entrada
    inputs = keras.Input(shape=img_array.shape[1:])
    x = inputs
    
    # Reconstruir el modelo capa por capa hasta la capa conv y hasta el final
    conv_output = None
    for layer in model.layers:
        x = layer(x)
        if layer.name == last_conv_layer_name:
            conv_output = x
    
    # Crear modelo que devuelve activaciones de conv y prediccion final
    grad_model = keras.Model(inputs, [conv_output, x])
    
    # Calcular gradientes
    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        conv_outputs, predictions = grad_model(img_tensor)
        # Tomar la prediccion (probabilidad de neumonia)
        class_channel = predictions[:, 0]
    
    # Gradiente de la prediccion respecto a las activaciones
    grads = tape.gradient(class_channel, conv_outputs)
    
    # Verificar que los gradientes existen
    if grads is None:
        print("   ADVERTENCIA: No se pudieron calcular gradientes")
        # Devolver heatmap uniforme como fallback
        return np.ones((18, 18), dtype=np.float32) * 0.5
    
    # Promedio de los gradientes por canal
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # Multiplicar cada canal por su importancia
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # Normalizar entre 0 y 1
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    
    return heatmap.numpy()


def apply_heatmap_to_image(img, heatmap):
    """
    Superpone el mapa de calor sobre la imagen original.
    """
    # Convertir imagen a array
    img_array = np.array(img)
    
    # Redimensionar heatmap al tamano de la imagen
    heatmap_resized = cv2.resize(heatmap, (img_array.shape[1], img_array.shape[0]))
    
    # Convertir a escala 0-255
    heatmap_colored = np.uint8(255 * heatmap_resized)
    
    # Aplicar colormap (rojo = alta activacion, azul = baja)
    heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
    
    # Convertir de BGR a RGB
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Si la imagen es escala de grises, convertir a RGB
    if len(img_array.shape) == 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    
    # Superponer heatmap sobre imagen (40% heatmap, 60% imagen)
    superimposed = cv2.addWeighted(img_array, 0.6, heatmap_colored, 0.4, 0)
    
    return superimposed


def save_result_image(img, clase, confianza, heatmap=None):
    """Guarda imagen con el resultado de la prediccion."""
    # Decidir si mostrar 1 o 2 imagenes
    if heatmap is not None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        
        # Imagen original con prediccion
        axes[0].imshow(img)
        axes[0].axis('off')
        axes[0].set_title('Imagen Original', fontsize=14)
        
        # Imagen con Grad-CAM
        superimposed = apply_heatmap_to_image(img, heatmap)
        axes[1].imshow(superimposed)
        axes[1].axis('off')
        axes[1].set_title('Grad-CAM: Zonas de atencion', fontsize=14)
        
        # Color segun clase
        if clase == 'PNEUMONIA':
            color = 'red'
        else:
            color = 'green'
        
        # Titulo general
        titulo = f"Prediccion: {clase} - Confianza: {confianza:.1f}%"
        fig.suptitle(titulo, fontsize=16, fontweight='bold', color=color)
        
    else:
        # Solo imagen original (sin Grad-CAM)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(img)
        ax.axis('off')
        
        if clase == 'PNEUMONIA':
            color = 'red'
        else:
            color = 'green'
        
        titulo = f"Prediccion: {clase}\nConfianza: {confianza:.1f}%"
        ax.set_title(titulo, fontsize=16, fontweight='bold', color=color)
    
    plt.tight_layout()
    
    # Guardar
    plots_dir = RESULTS_DIR / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    save_path = plots_dir / 'prediccion_gradcam.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"Imagen guardada: {save_path}")


def print_result(clase, confianza, probability):
    """Imprime el resultado en consola."""
    print("\n" + "="*50)
    print("RESULTADO")
    print("="*50)
    
    print(f"\nPrediccion: {clase}")
    print(f"Confianza:  {confianza:.1f}%")
    
    print(f"\nProbabilidades:")
    print(f"  NORMAL:    {(1-probability)*100:.1f}%")
    print(f"  PNEUMONIA: {probability*100:.1f}%")
    
    if confianza < 70:
        print("\nNOTA: Confianza baja, resultado poco fiable")
    
    print("="*50)


# ==================================================
# FUNCION PRINCIPAL
# ==================================================

def main():
    # Verificar que se paso una imagen como argumento
    if len(sys.argv) < 2:
        print("\nUso: python 04_predict.py <ruta_imagen>")
        print("\nEjemplo:")
        print("  python 04_predict.py ../data/processed/test/NORMAL/NORMAL_test_0001.jpeg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    print("\n" + "="*50)
    print("04 - PREDICCION INDIVIDUAL CON GRAD-CAM")
    print("="*50)
    
    # 1. Cargar modelo
    print("\n1. Cargando modelo...")
    model = load_model()
    
    # 2. Cargar imagen
    print(f"\n2. Cargando imagen...")
    img = load_image(image_path)
    print(f"   Ruta: {image_path}")
    print(f"   Tamano original: {img.size}")
    
    # 3. Preprocesar
    print(f"\n3. Preprocesando imagen...")
    img_array = preprocess_image(img)
    print(f"   Tamano final: {IMG_SIZE}")
    
    # 4. Predecir
    print("\n4. Realizando prediccion...")
    clase, confianza, probability = predict(model, img_array)
    
    # 5. Mostrar resultado
    print_result(clase, confianza, probability)
    
    # 6. Generar Grad-CAM
    print("\n5. Generando mapa de calor (Grad-CAM)...")
    last_conv_layer = get_last_conv_layer_name(model)
    
    if last_conv_layer:
        print(f"   Capa convolucional: {last_conv_layer}")
        heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer)
        print("   Grad-CAM generado correctamente")
    else:
        print("   ADVERTENCIA: No se encontro capa convolucional")
        heatmap = None
    
    # 7. Guardar imagen con resultado
    print("\n6. Guardando imagen con resultado...")
    save_result_image(img, clase, confianza, heatmap)
    
    print("\n" + "="*50)
    print("PREDICCION COMPLETADA")
    print("="*50 + "\n")


if __name__ == "__main__":
    main()
