"""
SCRIPT 01: ANALISIS EXPLORATORIO + REORGANIZACION DE DATOS

Este script hace:
1. Analiza los datos originales (conteo, balance, dimensiones)
2. Reorganiza los datos en 60% train, 20% cv, 20% test
3. Genera graficos de distribucion

EJECUTAR PRIMERO antes de entrenar.
"""

import os
import random
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pathlib import Path

from config import (
    DATA_RAW, DATA_PROCESSED, RESULTS_DIR,
    TRAIN_RATIO, CV_RATIO, TEST_RATIO, SEED
)

random.seed(SEED)
np.random.seed(SEED)


# ==================================================
# FUNCIONES DE ANALISIS
# ==================================================

def count_images_raw():
    """Cuenta imagenes en los datos originales."""
    counts = {}
    
    for split in ['train', 'test', 'val']:
        counts[split] = {}
        for clase in ['NORMAL', 'PNEUMONIA']:
            path = DATA_RAW / split / clase
            if path.exists():
                imgs = list(path.glob('*.jpeg')) + list(path.glob('*.jpg')) + list(path.glob('*.png'))
                counts[split][clase] = len(imgs)
            else:
                counts[split][clase] = 0
    
    return counts


def print_raw_analysis(counts):
    """Imprime analisis de datos originales."""
    print("\n" + "="*60)
    print("DATOS ORIGINALES (antes de reorganizar)")
    print("="*60)
    
    total_normal = 0
    total_pneumonia = 0
    
    for split in ['train', 'test', 'val']:
        n = counts[split]['NORMAL']
        p = counts[split]['PNEUMONIA']
        total_normal += n
        total_pneumonia += p
        total = n + p
        
        if total > 0:
            print(f"\n{split.upper():6s}: {total:4d} imagenes")
            print(f"  NORMAL:    {n:4d} ({100*n/total:5.1f}%)")
            print(f"  PNEUMONIA: {p:4d} ({100*p/total:5.1f}%)")
    
    total = total_normal + total_pneumonia
    print(f"\nTOTAL: {total} imagenes")
    print(f"  NORMAL:    {total_normal} ({100*total_normal/total:.1f}%)")
    print(f"  PNEUMONIA: {total_pneumonia} ({100*total_pneumonia/total:.1f}%)")
    
    ratio = total_pneumonia / total_normal if total_normal > 0 else 0
    print(f"\nRatio PNEUMONIA/NORMAL: {ratio:.2f}:1")
    
    if ratio > 2:
        print("ALERTA: Desbalanceo severo - usar class_weight en entrenamiento")


def analyze_dimensions():
    """Analiza dimensiones de una muestra de imagenes."""
    print("\n" + "="*60)
    print("ANALISIS DE DIMENSIONES")
    print("="*60)
    
    dimensions = []
    
    for split in ['train']:
        for clase in ['NORMAL', 'PNEUMONIA']:
            path = DATA_RAW / split / clase
            if path.exists():
                imgs = list(path.glob('*.jpeg'))[:30]
                for img_path in imgs:
                    img = Image.open(img_path)
                    dimensions.append(img.size)
    
    if dimensions:
        widths = [d[0] for d in dimensions]
        heights = [d[1] for d in dimensions]
        
        print(f"\nMuestra: {len(dimensions)} imagenes")
        print(f"Ancho:  min={min(widths)}, max={max(widths)}, promedio={int(np.mean(widths))}")
        print(f"Alto:   min={min(heights)}, max={max(heights)}, promedio={int(np.mean(heights))}")
        print("\nSe redimensionaran a 150x150 para el modelo")


# ==================================================
# FUNCIONES DE REORGANIZACION
# ==================================================

def collect_all_images():
    """Recolecta todas las imagenes de los datos originales."""
    all_normal = []
    all_pneumonia = []
    
    for split in ['train', 'test', 'val']:
        for clase, lista in [('NORMAL', all_normal), ('PNEUMONIA', all_pneumonia)]:
            path = DATA_RAW / split / clase
            if path.exists():
                for ext in ['*.jpeg', '*.jpg', '*.png']:
                    lista.extend(list(path.glob(ext)))
    
    return all_normal, all_pneumonia


def split_list(items, train_ratio, cv_ratio, test_ratio):
    """Divide una lista en train, cv, test."""
    random.shuffle(items)
    
    n = len(items)
    train_end = int(n * train_ratio)
    cv_end = train_end + int(n * cv_ratio)
    
    return items[:train_end], items[train_end:cv_end], items[cv_end:]


def create_directories():
    """Crea estructura de directorios para datos procesados."""
    for split in ['train', 'cv', 'test']:
        for clase in ['NORMAL', 'PNEUMONIA']:
            dir_path = DATA_PROCESSED / split / clase
            dir_path.mkdir(parents=True, exist_ok=True)
            
            # Limpiar si existe contenido previo
            for f in dir_path.glob('*'):
                f.unlink()


def copy_images(images, split, clase):
    """Copia imagenes al directorio destino."""
    dest_dir = DATA_PROCESSED / split / clase
    
    for i, img_path in enumerate(images):
        new_name = f"{clase}_{split}_{i:04d}{img_path.suffix}"
        shutil.copy2(img_path, dest_dir / new_name)


def reorganize_data():
    """Reorganiza todos los datos en 60/20/20."""
    print("\n" + "="*60)
    print("REORGANIZANDO DATOS: 60% TRAIN, 20% CV, 20% TEST")
    print("="*60)
    
    # Recolectar imagenes
    print("\nRecolectando imagenes...")
    all_normal, all_pneumonia = collect_all_images()
    print(f"  NORMAL: {len(all_normal)}")
    print(f"  PNEUMONIA: {len(all_pneumonia)}")
    
    # Crear directorios
    print("\nCreando directorios...")
    create_directories()
    
    # Dividir NORMAL
    train_n, cv_n, test_n = split_list(all_normal, TRAIN_RATIO, CV_RATIO, TEST_RATIO)
    
    # Dividir PNEUMONIA
    train_p, cv_p, test_p = split_list(all_pneumonia, TRAIN_RATIO, CV_RATIO, TEST_RATIO)
    
    # Copiar imagenes
    print("\nCopiando imagenes...")
    copy_images(train_n, 'train', 'NORMAL')
    copy_images(cv_n, 'cv', 'NORMAL')
    copy_images(test_n, 'test', 'NORMAL')
    copy_images(train_p, 'train', 'PNEUMONIA')
    copy_images(cv_p, 'cv', 'PNEUMONIA')
    copy_images(test_p, 'test', 'PNEUMONIA')
    
    # Resumen
    print("\n" + "-"*40)
    print("RESUMEN DE REORGANIZACION")
    print("-"*40)
    
    total = len(all_normal) + len(all_pneumonia)
    
    print(f"\nTRAIN ({len(train_n) + len(train_p)} imgs - {100*(len(train_n)+len(train_p))/total:.0f}%):")
    print(f"  NORMAL: {len(train_n)}, PNEUMONIA: {len(train_p)}")
    
    print(f"\nCV ({len(cv_n) + len(cv_p)} imgs - {100*(len(cv_n)+len(cv_p))/total:.0f}%):")
    print(f"  NORMAL: {len(cv_n)}, PNEUMONIA: {len(cv_p)}")
    
    print(f"\nTEST ({len(test_n) + len(test_p)} imgs - {100*(len(test_n)+len(test_p))/total:.0f}%):")
    print(f"  NORMAL: {len(test_n)}, PNEUMONIA: {len(test_p)}")
    
    print(f"\nDatos guardados en: {DATA_PROCESSED}")


def plot_distribution():
    """Genera grafico de distribucion de datos reorganizados."""
    print("\n" + "="*60)
    print("GENERANDO GRAFICO DE DISTRIBUCION")
    print("="*60)
    
    counts = {}
    for split in ['train', 'cv', 'test']:
        counts[split] = {}
        for clase in ['NORMAL', 'PNEUMONIA']:
            path = DATA_PROCESSED / split / clase
            counts[split][clase] = len(list(path.glob('*')))
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    for idx, split in enumerate(['train', 'cv', 'test']):
        vals = [counts[split]['NORMAL'], counts[split]['PNEUMONIA']]
        axes[idx].bar(['NORMAL', 'PNEUMONIA'], vals, color=['#2ecc71', '#e74c3c'])
        axes[idx].set_title(f'{split.upper()}', fontsize=14)
        axes[idx].set_ylabel('Cantidad')
        
        for i, v in enumerate(vals):
            axes[idx].text(i, v + 20, str(v), ha='center', fontsize=11)
    
    plt.suptitle('Distribucion de datos (60/20/20)', fontsize=14)
    plt.tight_layout()
    
    plots_dir = RESULTS_DIR / 'plots'
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    save_path = plots_dir / 'distribucion_datos.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"Grafico guardado: {save_path}")


# ==================================================
# FUNCION PRINCIPAL
# ==================================================

def main():
    print("\n" + "="*60)
    print("01 - ANALISIS EXPLORATORIO Y REORGANIZACION")
    print("="*60)
    
    # 1. Analisis de datos originales
    counts = count_images_raw()
    print_raw_analysis(counts)
    
    # 2. Analisis de dimensiones
    analyze_dimensions()
    
    # 3. Reorganizar datos
    reorganize_data()
    
    # 4. Grafico de distribucion
    plot_distribution()
    
    print("\n" + "="*60)
    print("COMPLETADO - Ahora ejecutar 02_train.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
