"""
SCRIPT 02: ENTRENAR MODELO CNN

Este script:
1. Carga los datos reorganizados (60% train, 20% cv)
2. Entrena una CNN simple
3. Guarda el modelo y las curvas de entrenamiento

EJECUTAR DESPUES de 01_eda.py
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
tf.get_logger().setLevel('ERROR')

from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from config import (
    DATA_PROCESSED, MODEL_DIR, RESULTS_DIR,
    IMG_SIZE, BATCH_SIZE, EPOCHS, LEARNING_RATE
)


# ==================================================
# FUNCIONES
# ==================================================

def calculate_class_weights():
    """Calcula pesos para compensar desbalanceo."""
    train_dir = DATA_PROCESSED / 'train'
    
    normal_count = len(list((train_dir / 'NORMAL').glob('*')))
    pneumonia_count = len(list((train_dir / 'PNEUMONIA').glob('*')))
    total = normal_count + pneumonia_count
    
    weight_normal = total / (2 * normal_count)
    weight_pneumonia = total / (2 * pneumonia_count)
    
    print(f"\nClass weights:")
    print(f"  NORMAL (0):    {weight_normal:.3f}")
    print(f"  PNEUMONIA (1): {weight_pneumonia:.3f}")
    
    return {0: weight_normal, 1: weight_pneumonia}


def prepare_data():
    """Prepara generadores de datos para train y cv."""
    # Data augmentation para train
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )
    
    # Solo rescale para cv
    cv_datagen = ImageDataGenerator(rescale=1./255)
    
    train_gen = train_datagen.flow_from_directory(
        str(DATA_PROCESSED / 'train'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=True
    )
    
    cv_gen = cv_datagen.flow_from_directory(
        str(DATA_PROCESSED / 'cv'),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )
    
    return train_gen, cv_gen


def create_model():
    """Crea modelo CNN simple."""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        MaxPooling2D(2, 2),
        
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train_model(model, train_gen, cv_gen, class_weights):
    """Entrena el modelo."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            str(MODEL_DIR / 'mejor_modelo.keras'),
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]
    
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=cv_gen,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    
    return history


def plot_training_curves(history):
    """Guarda curvas de entrenamiento."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss
    axes[0].plot(history.history['loss'], label='J_train')
    axes[0].plot(history.history['val_loss'], label='J_cv')
    axes[0].set_title('Funcion de Costo (Loss)')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(history.history['accuracy'], label='Train')
    axes[1].plot(history.history['val_accuracy'], label='CV')
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plots_dir = RESULTS_DIR / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    save_path = plots_dir / 'curvas_entrenamiento.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"\nCurvas guardadas: {save_path}")


def print_training_summary(history):
    """Imprime resumen del entrenamiento."""
    final_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    
    print("\n" + "="*60)
    print("RESUMEN DE ENTRENAMIENTO")
    print("="*60)
    print(f"\nJ_train (loss final): {final_loss:.4f}")
    print(f"J_cv (val_loss final): {final_val_loss:.4f}")
    print(f"Diferencia: {final_val_loss - final_loss:.4f}")
    
    if final_val_loss - final_loss > 0.1:
        print("\nALERTA: Posible overfitting (J_cv >> J_train)")
    elif final_loss > 0.5:
        print("\nALERTA: Posible underfitting (J_train alto)")
    else:
        print("\nModelo entrenado correctamente")
    
    print(f"\nAccuracy train: {final_acc:.4f}")
    print(f"Accuracy cv:    {final_val_acc:.4f}")


# ==================================================
# FUNCION PRINCIPAL
# ==================================================

def main():
    print("\n" + "="*60)
    print("02 - ENTRENAMIENTO DEL MODELO")
    print("="*60)
    
    # 1. Calcular class weights
    print("\n1. Calculando class weights...")
    class_weights = calculate_class_weights()
    
    # 2. Preparar datos
    print("\n2. Preparando datos...")
    train_gen, cv_gen = prepare_data()
    
    # 3. Crear modelo
    print("\n3. Creando modelo...")
    model = create_model()
    model.summary()
    
    # 4. Entrenar
    print("\n4. Entrenando modelo...")
    history = train_model(model, train_gen, cv_gen, class_weights)
    
    # 5. Guardar curvas
    print("\n5. Guardando curvas de entrenamiento...")
    plot_training_curves(history)
    
    # 6. Resumen
    print_training_summary(history)
    
    print("\n" + "="*60)
    print("COMPLETADO - Ahora ejecutar 03_evaluate.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
