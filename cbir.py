"""
CBIR - Content-Based Image Retrieval
Поиск изображений по содержимому на основе цветовых гистограмм.
"""

import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict


# ============================================================================
# БЛОК 1: Извлечение признаков (отвечает Студент А)
# ============================================================================

def extract_color_histogram(image: np.ndarray, bins: int = 16,
                            color_space: str = 'hsv') -> np.ndarray:
    """
    Извлекает цветовую гистограмму из изображения.
    
    Args:
        image: Входное изображение (BGR формат OpenCV)
        bins: Количество бинов на каждый канал
        color_space: 'hsv' или 'rgb'
    
    Returns:
        Нормализованный вектор признаков (1D numpy array)
    """
    if color_space == 'hsv':
        image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # Диапазоны HSV: H(0-180), S(0-256), V(0-256)
        ranges = [(0, 180), (0, 256), (0, 256)]
    else:  # rgb
        ranges = [(0, 256), (0, 256), (0, 256)]
    
    # Вычисляем 3D гистограмму
    hist = cv2.calcHist([image], [0, 1, 2], None,
                        [bins, bins, bins],
                        [ranges[0], ranges[1], ranges[2]])
    
    # Нормализуем гистограмму (чтобы не зависеть от размера изображения)
    cv2.normalize(hist, hist)
    
    # Возвращаем плоский вектор
    return hist.flatten()


# ============================================================================
# БЛОК 2: Метрики расстояния (отвечает Студент Б)
# ============================================================================

def chi_square_distance(hist1: np.ndarray, hist2: np.ndarray) -> float:
    """Метрика Хи-квадрат. Меньше значение = больше сходство."""
    return 0.5 * np.sum(((hist1 - hist2) ** 2) / (hist1 + hist2 + 1e-10))


def correlation_distance(hist1: np.ndarray, hist2: np.ndarray) -> float:
    """Корреляция. Больше значение = больше сходство. Возвращаем 1 - corr для единообразия."""
    corr = np.corrcoef(hist1, hist2)[0, 1]
    return 1.0 - corr


def intersection_distance(hist1: np.ndarray, hist2: np.ndarray) -> float:
    """Пересечение гистограмм. Больше значение = больше сходство."""
    inter = np.minimum(hist1, hist2).sum()
    # Возвращаем "расстояние": 1 - нормализованное пересечение
    return 1.0 - inter / (np.sum(hist1) + 1e-10)


# Словарь доступных метрик
METRICS = {
    'chi_square': chi_square_distance,
    'correlation': correlation_distance,
    'intersection': intersection_distance,
}


# ============================================================================
# БЛОК 3: Основной класс CBIR (совместная работа)
# ============================================================================

class CBIREngine:
    """Движок поиска изображений по содержимому."""
    
    def __init__(self, bins: int = 16, color_space: str = 'hsv'):
        self.bins = bins
        self.color_space = color_space
        self.index: Dict[str, np.ndarray] = {}  # {путь: вектор признаков}
    
    def build_index(self, dataset_path: str, extensions: Tuple[str, ...] = ('*.jpg', '*.png', '*.jpeg')):
        """
        Строит индекс по всем изображениям в папке.
        """
        self.index = {}
        files = []
        for ext in extensions:
            files.extend(glob.glob(os.path.join(dataset_path, '**', ext), recursive=True))
        
        print(f"[CBIR] Найдено изображений: {len(files)}")
        
        for i, path in enumerate(files):
            img = cv2.imread(path)
            if img is None:
                print(f"[CBIR] Не удалось прочитать: {path}")
                continue
            
            features = extract_color_histogram(img, self.bins, self.color_space)
            self.index[path] = features
            
            if (i + 1) % 50 == 0:
                print(f"[CBIR] Обработано: {i + 1}/{len(files)}")
        
        print(f"[CBIR] Индекс построен. Размер: {len(self.index)} изображений.")
    
    def search(self, query_image: np.ndarray, top_n: int = 5,
               metric_name: str = 'chi_square') -> List[Tuple[str, float]]:
        """
        Ищет top_n наиболее похожих изображений.
        
        Returns:
            Список пар (путь_к_файлу, расстояние)
        """
        if metric_name not in METRICS:
            raise ValueError(f"Неизвестная метрика: {metric_name}")
        
        metric_fn = METRICS[metric_name]
        query_features = extract_color_histogram(query_image, self.bins, self.color_space)
        
        # Считаем расстояния до всех изображений в базе
        distances = []
        for path, features in self.index.items():
            dist = metric_fn(query_features, features)
            distances.append((path, dist))
        
        # Сортируем по возрастанию расстояния (меньше = лучше)
        distances.sort(key=lambda x: x[1])
        
        return distances[:top_n]


# ============================================================================
# БЛОК 4: Визуализация (отвечает Студент Б)
# ============================================================================

def visualize_search_results(query_image: np.ndarray,
                             results: List[Tuple[str, float]],
                             metric_name: str,
                             save_path: str = None):
    """
    Визуализирует запрос и топ-N найденных изображений.
    """
    n_results = len(results)
    fig, axes = plt.subplots(2, n_results + 1, figsize=(15, 6))
    
    # Запрос
    axes[0, 0].imshow(cv2.cvtColor(query_image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Запрос', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    axes[1, 0].axis('off')
    
    # Результаты
    for i, (path, dist) in enumerate(results):
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        axes[0, i + 1].imshow(img)
        axes[0, i + 1].set_title(f'#{i+1}', fontsize=11)
        axes[0, i + 1].axis('off')
        
        axes[1, i + 1].text(0.5, 0.5, f'dist = {dist:.4f}',
                            ha='center', va='center', fontsize=11,
                            transform=axes[1, i + 1].transAxes)
        axes[1, i + 1].axis('off')
    
    fig.suptitle(f'CBIR Results (metric: {metric_name})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[CBIR] Результат сохранен: {save_path}")
    
    plt.show()


# ============================================================================
# БЛОК 5: Сравнение метрик (отвечает Студент А)
# ============================================================================

def compare_metrics(engine: CBIREngine, query_image: np.ndarray, top_n: int = 5):
    """Сравнивает результаты поиска для разных метрик."""
    fig, axes = plt.subplots(len(METRICS), top_n + 1,
                             figsize=(15, 4 * len(METRICS)))
    
    # Запрос
    query_rgb = cv2.cvtColor(query_image, cv2.COLOR_BGR2RGB)
    for row in range(len(METRICS)):
        axes[row, 0].imshow(query_rgb)
        axes[row, 0].set_title('Запрос', fontweight='bold')
        axes[row, 0].axis('off')
    
    # Для каждой метрики
    for row, metric_name in enumerate(METRICS.keys()):
        results = engine.search(query_image, top_n=top_n, metric_name=metric_name)
        
        for col, (path, dist) in enumerate(results):
            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            axes[row, col + 1].imshow(img)
            axes[row, col + 1].set_title(f'd={dist:.3f}', fontsize=10)
            axes[row, col + 1].axis('off')
        
        axes[row, 0].set_ylabel(metric_name, fontsize=12, rotation=90, labelpad=20)
    
    plt.suptitle('Сравнение метрик расстояния', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('metrics_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()


# ============================================================================
# БЛОК 6: Запуск (демонстрация)
# ============================================================================

def main():
    # Путь к датасету изображений
    DATASET_PATH = 'dataset'  # Создайте папку и положите туда картинки
    
    # Проверяем, существует ли датасет
    if not os.path.exists(DATASET_PATH):
        print(f"[!] Создайте папку '{DATASET_PATH}' и положите туда изображения.")
        print("[!] Для теста можно скачать Caltech-101 или Oxford Flowers.")
        return
    
    # 1. Создаем движок и строим индекс
    engine = CBIREngine(bins=16, color_space='hsv')
    engine.build_index(DATASET_PATH)
    
    if len(engine.index) == 0:
        print("[!] Датасет пуст.")
        return
    
    # 2. Берем случайное изображение как запрос
    query_path = list(engine.index.keys())[0]
    query_image = cv2.imread(query_path)
    print(f"\n[CBIR] Запрос: {query_path}")
    
    # 3. Поиск с одной метрикой
    results = engine.search(query_image, top_n=5, metric_name='chi_square')
    print("\n[CBIR] Топ-5 результатов (chi_square):")
    for i, (path, dist) in enumerate(results):
        print(f"  {i+1}. {os.path.basename(path)} | dist={dist:.4f}")
    
    # 4. Визуализация
    visualize_search_results(query_image, results, 'chi_square',
                             save_path='cbir_result.png')
    
    # 5. Сравнение всех метрик
    compare_metrics(engine, query_image, top_n=5)


if __name__ == '__main__':
    main()