"""
SCRIPT 03: EVALUAR MODELO

Este script:
1. Carga el modelo entrenado
2. Calcula J_train, J_cv, J_test (funciones de costo)
3. Genera matriz de confusion y reporte de clasificacion
4. Diagnostica overfitting/underfitting

EJECUTAR DESPUES de 02_train.py
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

from config import DATA_PROCESSED, MODEL_DIR, RESULTS_DIR, IMG_SIZE, BATCH_SIZE


# ==================================================
# FUNCIONES
# ==================================================

def load_model():
    """Carga el modelo entrenado."""
    model_path = MODEL_DIR / 'mejor_modelo.keras'
    
    if not model_path.exists():
        # Intentar con .h5 por compatibilidad
        model_path = MODEL_DIR / 'mejor_modelo.h5'
    
    model = keras.models.load_model(str(model_path), compile=False)
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"Modelo cargado: {model_path.name}")
    return model


def prepare_generator(split):
    """Prepara generador de datos para un split."""
    datagen = ImageDataGenerator(rescale=1./255)
    
    gen = datagen.flow_from_directory(
        str(DATA_PROCESSED / split),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    return gen


def calculate_cost(model, generator, name):
    """Calcula funcion de costo (loss) para un conjunto."""
    results = model.evaluate(generator, verbose=0)
    loss = results[0]
    acc = results[1]
    
    print(f"J_{name:5s} = {loss:.6f}  (accuracy: {acc:.4f})")
    return loss, acc


def evaluate_predictions(model, generator):
    """Genera predicciones y matriz de confusion."""
    predictions = model.predict(generator, verbose=0)
    y_pred = (predictions > 0.5).astype(int).flatten()
    y_true = generator.classes
    
    cm = confusion_matrix(y_true, y_pred)
    
    return y_true, y_pred, cm


def plot_confusion_matrix(cm):
    """Guarda matriz de confusion."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['NORMAL', 'PNEUMONIA'],
        yticklabels=['NORMAL', 'PNEUMONIA']
    )
    plt.title('Matriz de Confusion - Test')
    plt.ylabel('Etiqueta Real')
    plt.xlabel('Etiqueta Predicha')
    plt.tight_layout()
    
    plots_dir = RESULTS_DIR / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    save_path = plots_dir / 'matriz_confusion.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"\nMatriz guardada: {save_path}")


def print_classification_report(y_true, y_pred):
    """Imprime reporte de clasificacion."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=['NORMAL', 'PNEUMONIA'],
        digits=4
    )
    
    print("\n" + "="*60)
    print("REPORTE DE CLASIFICACION (TEST)")
    print("="*60)
    print(report)


def analyze_cost_functions(j_train, j_cv, j_test):
    """Analiza funciones de costo para diagnostico."""
    print("\n" + "="*60)
    print("ANALISIS DE FUNCIONES DE COSTO")
    print("="*60)
    
    print(f"\nJ_train = {j_train:.6f}")
    print(f"J_cv    = {j_cv:.6f}")
    print(f"J_test  = {j_test:.6f}")
    
    diff_cv = j_cv - j_train
    diff_test = j_test - j_train
    
    print(f"\nDiferencia J_cv - J_train:   {diff_cv:.6f}")
    print(f"Diferencia J_test - J_train: {diff_test:.6f}")
    
    print("\n" + "-"*40)
    print("DIAGNOSTICO:")
    print("-"*40)
    
    diagnostico = []
    
    # High bias (underfitting)
    if j_train > 0.4:
        diagnostico.append("HIGH BIAS (underfitting)")
        diagnostico.append("  - J_train alto: el modelo no aprende bien")
        diagnostico.append("  - Solucion: modelo mas complejo, mas epochs")
    
    # High variance (overfitting)
    if diff_cv > 0.1:
        diagnostico.append("HIGH VARIANCE (overfitting)")
        diagnostico.append("  - J_cv >> J_train: el modelo memoriza")
        diagnostico.append("  - Solucion: mas regularizacion, mas datos")
    
    # Modelo bueno
    if j_train < 0.3 and diff_cv < 0.1 and diff_test < 0.15:
        diagnostico.append("MODELO BUENO")
        diagnostico.append("  - Buen balance entre bias y variance")
        diagnostico.append("  - El modelo generaliza correctamente")
    
    # Diferencia cv vs test
    if abs(j_test - j_cv) > 0.1:
        diagnostico.append("ALERTA: Gran diferencia entre J_cv y J_test")
        diagnostico.append("  - Posible: distribucion diferente en test")
    
    if not diagnostico:
        diagnostico.append("Sin diagnostico claro - revisar metricas manualmente")
    
    for linea in diagnostico:
        print(linea)


def plot_metrics_summary(j_train, j_cv, j_test, acc_test, y_true, y_pred):
    """Genera un plot resumen con todas las metricas."""
    from sklearn.metrics import precision_score, recall_score, f1_score
    
    # Calcular metricas de clasificacion
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    # Crear figura con 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # --- Plot 1: Funciones de costo ---
    ax1 = axes[0]
    splits = ['Train', 'CV', 'Test']
    j_values = [j_train, j_cv, j_test]
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    
    bars = ax1.bar(splits, j_values, color=colors, edgecolor='black', linewidth=1.2)
    ax1.set_ylabel('Costo (Loss)', fontsize=12)
    ax1.set_title('Funciones de Costo (J)', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, max(j_values) * 1.3)
    
    # Agregar valores sobre las barras
    for bar, val in zip(bars, j_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Linea de referencia
    ax1.axhline(y=0.3, color='gray', linestyle='--', alpha=0.7, label='Umbral alto')
    ax1.legend(loc='upper right')
    
    # --- Plot 2: Metricas de clasificacion ---
    ax2 = axes[1]
    metricas = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    valores = [acc_test, precision, recall, f1]
    colores = ['#9b59b6', '#1abc9c', '#f39c12', '#e74c3c']
    
    bars2 = ax2.bar(metricas, valores, color=colores, edgecolor='black', linewidth=1.2)
    ax2.set_ylabel('Valor', fontsize=12)
    ax2.set_title('Metricas de Clasificacion (Test)', fontsize=14, fontweight='bold')
    ax2.set_ylim(0, 1.15)
    
    # Agregar valores sobre las barras
    for bar, val in zip(bars2, valores):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.2%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Linea de referencia
    ax2.axhline(y=0.9, color='green', linestyle='--', alpha=0.7, label='Objetivo 90%')
    ax2.legend(loc='upper right')
    
    plt.tight_layout()
    
    # Guardar
    plots_dir = RESULTS_DIR / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    save_path = plots_dir / 'metricas_resumen.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"Grafico de metricas guardado: {save_path}")


# ==================================================
# FUNCION PRINCIPAL
# ==================================================

def main():
    print("\n" + "="*60)
    print("03 - EVALUACION DEL MODELO")
    print("="*60)
    
    # 1. Cargar modelo
    print("\n1. Cargando modelo...")
    model = load_model()
    
    # 2. Preparar generadores
    print("\n2. Preparando datos...")
    train_gen = prepare_generator('train')
    cv_gen = prepare_generator('cv')
    test_gen = prepare_generator('test')
    
    # 3. Calcular funciones de costo
    print("\n3. Calculando funciones de costo...")
    j_train, acc_train = calculate_cost(model, train_gen, 'train')
    j_cv, acc_cv = calculate_cost(model, cv_gen, 'cv')
    j_test, acc_test = calculate_cost(model, test_gen, 'test')
    
    # 4. Predicciones en test
    print("\n4. Generando predicciones en test...")
    y_true, y_pred, cm = evaluate_predictions(model, test_gen)
    
    # 5. Matriz de confusion
    plot_confusion_matrix(cm)
    
    # 6. Reporte de clasificacion
    print_classification_report(y_true, y_pred)
    
    # 7. Analisis de funciones de costo
    analyze_cost_functions(j_train, j_cv, j_test)
    
    # 8. Grafico resumen de metricas
    print("\n8. Generando grafico resumen...")
    plot_metrics_summary(j_train, j_cv, j_test, acc_test, y_true, y_pred)
    
    print("\n" + "="*60)
    print("EVALUACION COMPLETADA")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
