"""
Сравнение методов сегментации изображений.
Методы: пороговая (Отсу), кластеризация (K-Means), морфологические операции.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List


# ============================================================================
# БЛОК 1: Пороговая сегментация (отвечает Студент А)
# ============================================================================

def threshold_otsu(image: np.ndarray) -> np.ndarray:
    """
    Пороговая сегментация методом Отсу.
    Автоматически подбирает оптимальный порог для бинаризации.
    """
    # Переводим в оттенки серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Применяем размытие для уменьшения шума
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Метод Отсу автоматически находит порог
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    return binary


def threshold_adaptive(image: np.ndarray, block_size: int = 15) -> np.ndarray:
    """
    Адаптивная пороговая сегментация.
    Порог вычисляется локально для каждого пикселя.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Адаптивный порог (среднее значение в окрестности)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block_size, 2
    )
    
    return binary


# ============================================================================
# БЛОК 2: Кластеризация K-Means (отвечает Студент Б)
# ============================================================================

def kmeans_segmentation(image: np.ndarray, k: int = 3) -> np.ndarray:
    """
    Сегментация с помощью кластеризации K-Means в цветовом пространстве.
    """
    # Переводим в RGB для более естественной кластеризации
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Изменяем форму изображения для кластеризации
    pixel_values = img_rgb.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)
    
    # Параметры K-Means
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    
    # Применяем K-Means
    _, labels, centers = cv2.kmeans(
        pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )
    
    # Преобразуем центры кластеров в uint8
    centers = np.uint8(centers)
    
    # Создаем сегментированное изображение
    segmented = centers[labels.flatten()]
    segmented = segmented.reshape(img_rgb.shape)
    
    # Переводим обратно в BGR
    segmented_bgr = cv2.cvtColor(segmented, cv2.COLOR_RGB2BGR)
    
    return segmented_bgr


def kmeans_binary_mask(image: np.ndarray, k: int = 3, target_cluster: int = 0) -> np.ndarray:
    """
    Создает бинарную маску для конкретного кластера (например, цветок).
    """
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pixel_values = img_rgb.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)
    
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(
        pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )
    
    # Создаем маску для выбранного кластера
    mask = (labels.flatten() == target_cluster).astype(np.uint8) * 255
    mask = mask.reshape(image.shape[:2])
    
    return mask


# ============================================================================
# БЛОК 3: Морфологические операции (отвечает Студент А)
# ============================================================================

def morphological_operations(binary_mask: np.ndarray, operation: str = 'closing',
                            kernel_size: int = 5) -> np.ndarray:
    """
    Применяет морфологические операции для очистки маски.
    
    Args:
        binary_mask: Бинарное изображение
        operation: 'erosion', 'dilation', 'opening', 'closing'
        kernel_size: Размер ядра
    """
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    
    if operation == 'erosion':
        result = cv2.erode(binary_mask, kernel, iterations=1)
    elif operation == 'dilation':
        result = cv2.dilate(binary_mask, kernel, iterations=1)
    elif operation == 'opening':
        # Эрозия, затем дилатация (убирает мелкие объекты)
        result = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    elif operation == 'closing':
        # Дилатация, затем эрозия (заполняет дыры)
        result = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    else:
        raise ValueError(f"Неизвестная операция: {operation}")
    
    return result


# ============================================================================
# БЛОК 4: Комбинированная сегментация (совместная работа)
# ============================================================================

def combined_segmentation(image: np.ndarray, k: int = 3) -> np.ndarray:
    """
    Комбинированный метод: K-Means + морфологические операции.
    """
    # Шаг 1: K-Means сегментация
    segmented = kmeans_segmentation(image, k)
    
    # Шаг 2: Переводим в оттенки серого и применяем порог Отсу
    gray = cv2.cvtColor(segmented, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Шаг 3: Морфологическое закрытие (заполняем дыры)
    cleaned = morphological_operations(binary, 'closing', kernel_size=7)
    
    # Шаг 4: Морфологическое открытие (убираем шум)
    final = morphological_operations(cleaned, 'opening', kernel_size=3)
    
    return final


# ============================================================================
# БЛОК 5: Визуализация (отвечает Студент Б)
# ============================================================================

def visualize_segmentation(image: np.ndarray, save_path: str = None):
    """
    Визуализирует все методы сегментации для одного изображения.
    """
    # Применяем все методы
    otsu = threshold_otsu(image)
    adaptive = threshold_adaptive(image)
    kmeans = kmeans_segmentation(image, k=3)
    combined = combined_segmentation(image, k=3)
    
    # Создаем фигуру
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Оригинальное изображение
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title('Оригинал', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Метод Отсу
    axes[0, 1].imshow(otsu, cmap='gray')
    axes[0, 1].set_title('Пороговая (Отсу)', fontsize=12)
    axes[0, 1].axis('off')
    
    # Адаптивный порог
    axes[0, 2].imshow(adaptive, cmap='gray')
    axes[0, 2].set_title('Адаптивный порог', fontsize=12)
    axes[0, 2].axis('off')
    
    # K-Means
    kmeans_rgb = cv2.cvtColor(kmeans, cv2.COLOR_BGR2RGB)
    axes[1, 0].imshow(kmeans_rgb)
    axes[1, 0].set_title('K-Means (k=3)', fontsize=12)
    axes[1, 0].axis('off')
    
    # Комбинированный метод
    axes[1, 1].imshow(combined, cmap='gray')
    axes[1, 1].set_title('K-Means + Морфология', fontsize=12)
    axes[1, 1].axis('off')
    
    # Пустой subplot
    axes[1, 2].axis('off')
    axes[1, 2].text(0.5, 0.5, 
                    'Морфологические операции:\n'
                    '• Erosion (сужение)\n'
                    '• Dilation (расширение)\n'
                    '• Opening (открытие)\n'
                    '• Closing (закрытие)',
                    ha='center', va='center', fontsize=10,
                    transform=axes[1, 2].transAxes,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Сравнение методов сегментации', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Segmentation] Результат сохранен: {save_path}")
    
    plt.show()


def visualize_morphological_steps(binary_mask: np.ndarray, save_path: str = None):
    """
    Показывает пошаговое применение морфологических операций.
    """
    erosion = morphological_operations(binary_mask, 'erosion', 5)
    dilation = morphological_operations(binary_mask, 'dilation', 5)
    opening = morphological_operations(binary_mask, 'opening', 5)
    closing = morphological_operations(binary_mask, 'closing', 5)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    axes[0, 0].imshow(binary_mask, cmap='gray')
    axes[0, 0].set_title('Исходная маска', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(erosion, cmap='gray')
    axes[0, 1].set_title('Erosion (сужение)', fontsize=12)
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(dilation, cmap='gray')
    axes[0, 2].set_title('Dilation (расширение)', fontsize=12)
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(opening, cmap='gray')
    axes[1, 0].set_title('Opening (открытие)', fontsize=12)
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(closing, cmap='gray')
    axes[1, 1].set_title('Closing (закрытие)', fontsize=12)
    axes[1, 1].axis('off')
    
    axes[1, 2].axis('off')
    axes[1, 2].text(0.5, 0.5,
                    'Opening = Erosion → Dilation\n'
                    '(убирает мелкие объекты)\n\n'
                    'Closing = Dilation → Erosion\n'
                    '(заполняет дыры)',
                    ha='center', va='center', fontsize=11,
                    transform=axes[1, 2].transAxes,
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    plt.suptitle('Морфологические операции', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Segmentation] Результат сохранен: {save_path}")
    
    plt.show()


# ============================================================================
# БЛОК 6: Запуск (демонстрация)
# ============================================================================

def main():
    # Путь к датасету
    DATASET_PATH = 'dataset'
    
    if not os.path.exists(DATASET_PATH):
        print(f"[!] Папка '{DATASET_PATH}' не найдена.")
        return
    
    # Получаем список изображений
    image_files = []
    for ext in ['*.jpg', '*.png', '*.jpeg']:
        image_files.extend(glob.glob(os.path.join(DATASET_PATH, '**', ext), recursive=True))
    
    if len(image_files) == 0:
        print("[!] Изображения не найдены.")
        return
    
    print(f"[Segmentation] Найдено изображений: {len(image_files)}")
    
    # Берем первое изображение для демонстрации
    image_path = image_files[0]
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"[!] Не удалось прочитать: {image_path}")
        return
    
    print(f"\n[Segmentation] Обрабатываем: {image_path}")
    
    # 1. Визуализация всех методов
    visualize_segmentation(image, save_path='segmentation_comparison.png')
    
    # 2. Показываем морфологические операции на примере метода Отсу
    otsu_mask = threshold_otsu(image)
    visualize_morphological_steps(otsu_mask, save_path='morphological_steps.png')
    
    # 3. Обрабатываем несколько изображений для сравнения
    print("\n[Segmentation] Обрабатываем 5 случайных изображений...")
    fig, axes = plt.subplots(5, 4, figsize=(16, 20))
    
    for i in range(min(5, len(image_files))):
        img = cv2.imread(image_files[i])
        if img is None:
            continue
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        otsu = threshold_otsu(img)
        kmeans = kmeans_segmentation(img, k=3)
        combined = combined_segmentation(img, k=3)
        
        axes[i, 0].imshow(img_rgb)
        axes[i, 0].set_title(f'Оригинал #{i+1}', fontsize=10)
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(otsu, cmap='gray')
        axes[i, 1].set_title('Отсу', fontsize=10)
        axes[i, 1].axis('off')
        
        kmeans_rgb = cv2.cvtColor(kmeans, cv2.COLOR_BGR2RGB)
        axes[i, 2].imshow(kmeans_rgb)
        axes[i, 2].set_title('K-Means', fontsize=10)
        axes[i, 2].axis('off')
        
        axes[i, 3].imshow(combined, cmap='gray')
        axes[i, 3].set_title('Комбинированный', fontsize=10)
        axes[i, 3].axis('off')
    
    plt.suptitle('Сравнение методов на разных изображениях', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('segmentation_multiple.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n[Segmentation] Готово! Результаты сохранены.")


if __name__ == '__main__':
    import glob
    main()