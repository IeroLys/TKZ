"""
Разработка и сравнение фильтров шумоподавления.
Методы: медианный фильтр, фильтр Гаусса, двусторонний фильтр.
Типы шума: "соль и перец", гауссов шум.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple


# ============================================================================
# БЛОК 1: Добавление шума (отвечает Студент А)
# ============================================================================

def add_salt_pepper_noise(image: np.ndarray, salt_prob: float = 0.02,
                          pepper_prob: float = 0.02) -> np.ndarray:
    """
    Добавляет импульсный шум "соль и перец".
    
    Args:
        image: Исходное изображение
        salt_prob: Вероятность появления белого пикселя (соль)
        pepper_prob: Вероятность появления чёрного пикселя (перец)
    """
    noisy = image.copy()
    h, w = image.shape[:2]
    
    # Соль (белые пиксели = 255)
    num_salt = int(h * w * salt_prob)
    salt_coords = [np.random.randint(0, i, num_salt) for i in (h, w)]
    noisy[salt_coords[0], salt_coords[1]] = 255
    
    # Перец (чёрные пиксели = 0)
    num_pepper = int(h * w * pepper_prob)
    pepper_coords = [np.random.randint(0, i, num_pepper) for i in (h, w)]
    noisy[pepper_coords[0], pepper_coords[1]] = 0
    
    return noisy


def add_gaussian_noise(image: np.ndarray, mean: float = 0,
                       sigma: float = 25) -> np.ndarray:
    """
    Добавляет гауссов шум.
    
    Args:
        image: Исходное изображение
        mean: Среднее значение шума
        sigma: Стандартное отклонение (интенсивность шума)
    """
    noisy = image.copy().astype(np.float32)
    noise = np.random.normal(mean, sigma, noisy.shape)
    noisy = noisy + noise
    # Ограничиваем диапазон [0, 255]
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    return noisy


# ============================================================================
# БЛОК 2: Фильтры шумоподавления (отвечает Студент Б)
# ============================================================================

def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Медианный фильтр — нелинейный фильтр.
    Отлично убирает импульсный шум "соль и перец", сохраняя границы.
    """
    return cv2.medianBlur(image, kernel_size)


def gaussian_filter(image: np.ndarray, kernel_size: int = 5,
                    sigma: float = 0) -> np.ndarray:
    """
    Фильтр Гаусса — линейный фильтр.
    Отлично убирает гауссов шум, но размывает границы.
    """
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


def bilateral_filter(image: np.ndarray, d: int = 9,
                     sigma_color: float = 75,
                     sigma_space: float = 75) -> np.ndarray:
    """
    Двусторонний фильтр — сохраняет границы при сглаживании.
    Компромисс между Гауссом и медианным.
    """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


# ============================================================================
# БЛОК 3: Метрики качества (отвечает Студент А)
# ============================================================================

def calculate_psnr(original: np.ndarray, processed: np.ndarray) -> float:
    """
    PSNR (Peak Signal-to-Noise Ratio) — отношение сигнал/шум.
    Чем выше значение, тем лучше качество (обычно 20-40 дБ).
    """
    mse = np.mean((original.astype(np.float32) - processed.astype(np.float32)) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 10 * np.log10((max_pixel ** 2) / mse)
    return psnr


def calculate_ssim(original: np.ndarray, processed: np.ndarray) -> float:
    """
    SSIM (Structural Similarity Index) — индекс структурного сходства.
    Значение от -1 до 1, где 1 — идеальное сходство.
    """
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    
    img1 = original.astype(np.float32)
    img2 = processed.astype(np.float32)
    
    mu1 = cv2.GaussianBlur(img1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(img2, (11, 11), 1.5)
    
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    
    sigma1_sq = cv2.GaussianBlur(img1 ** 2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 ** 2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (11, 11), 1.5) - mu1_mu2
    
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return np.mean(ssim_map)


# ============================================================================
# БЛОК 4: Визуализация (отвечает Студент Б)
# ============================================================================

def visualize_denoising(original: np.ndarray, noisy: np.ndarray,
                        median_result: np.ndarray, gaussian_result: np.ndarray,
                        bilateral_result: np.ndarray, noise_type: str,
                        save_path: str = None):
    """
    Визуализирует результаты шумоподавления.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Оригинальное изображение
    axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Оригинал', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Зашумлённое изображение
    axes[0, 1].imshow(cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f'Зашумлённое ({noise_type})', fontsize=12)
    axes[0, 1].axis('off')
    
    # Медианный фильтр
    axes[0, 2].imshow(cv2.cvtColor(median_result, cv2.COLOR_BGR2RGB))
    psnr_m = calculate_psnr(original, median_result)
    ssim_m = calculate_ssim(original, median_result)
    axes[0, 2].set_title(f'Медианный фильтр\nPSNR={psnr_m:.2f}, SSIM={ssim_m:.3f}', fontsize=12)
    axes[0, 2].axis('off')
    
    # Фильтр Гаусса
    axes[1, 0].imshow(cv2.cvtColor(gaussian_result, cv2.COLOR_BGR2RGB))
    psnr_g = calculate_psnr(original, gaussian_result)
    ssim_g = calculate_ssim(original, gaussian_result)
    axes[1, 0].set_title(f'Фильтр Гаусса\nPSNR={psnr_g:.2f}, SSIM={ssim_g:.3f}', fontsize=12)
    axes[1, 0].axis('off')
    
    # Двусторонний фильтр
    axes[1, 1].imshow(cv2.cvtColor(bilateral_result, cv2.COLOR_BGR2RGB))
    psnr_b = calculate_psnr(original, bilateral_result)
    ssim_b = calculate_ssim(original, bilateral_result)
    axes[1, 1].set_title(f'Двусторонний фильтр\nPSNR={psnr_b:.2f}, SSIM={ssim_b:.3f}', fontsize=12)
    axes[1, 1].axis('off')
    
    # Пустой subplot с легендой
    axes[1, 2].axis('off')
    axes[1, 2].text(0.1, 0.5,
                    'Метрики качества:\n\n'
                    'PSNR (дБ):\n'
                    '• >30 — отличное качество\n'
                    '• 25-30 — хорошее\n'
                    '• 20-25 — удовлетворительное\n'
                    '• <20 — плохое\n\n'
                    'SSIM:\n'
                    '• 0.9-1.0 — отличное сходство\n'
                    '• 0.7-0.9 — хорошее\n'
                    '• <0.7 — плохое',
                    ha='left', va='center', fontsize=11,
                    transform=axes[1, 2].transAxes,
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.suptitle(f'Сравнение методов шумоподавления ({noise_type})', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Denoising] Результат сохранен: {save_path}")
    
    plt.show()


def visualize_kernel_comparison(image: np.ndarray, noisy: np.ndarray,
                                noise_type: str, save_path: str = None):
    """
    Показывает влияние размера ядра на результат фильтрации.
    """
    kernel_sizes = [3, 5, 7, 9]
    
    fig, axes = plt.subplots(2, len(kernel_sizes) + 1, figsize=(20, 10))
    
    # Оригинальное и зашумлённое
    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Оригинал', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[1, 0].imshow(cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f'Зашумлённое', fontsize=12)
    axes[1, 0].axis('off')
    
    # Медианный фильтр с разными ядрами
    for i, k in enumerate(kernel_sizes):
        result = median_filter(noisy, k)
        psnr = calculate_psnr(image, result)
        ssim = calculate_ssim(image, result)
        
        axes[0, i + 1].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        axes[0, i + 1].set_title(f'Медианный k={k}\nPSNR={psnr:.2f}', fontsize=11)
        axes[0, i + 1].axis('off')
        
        result_g = gaussian_filter(noisy, k)
        psnr_g = calculate_psnr(image, result_g)
        
        axes[1, i + 1].imshow(cv2.cvtColor(result_g, cv2.COLOR_BGR2RGB))
        axes[1, i + 1].set_title(f'Гаусс k={k}\nPSNR={psnr_g:.2f}', fontsize=11)
        axes[1, i + 1].axis('off')
    
    plt.suptitle(f'Влияние размера ядра ({noise_type})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


# ============================================================================
# БЛОК 5: Запуск и эксперименты (совместная работа)
# ============================================================================

def main():
    # Путь к изображению (берём из датасета)
    import glob
    image_files = glob.glob('dataset/**/*.jpg', recursive=True)
    
    if len(image_files) == 0:
        print("[!] Изображения не найдены в папке dataset/")
        return
    
    # Берём первое изображение
    image_path = image_files[0]
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"[!] Не удалось прочитать: {image_path}")
        return
    
    print(f"[Denoising] Исходное изображение: {image_path}")
    print(f"[Denoising] Размер: {image.shape}")
    
    # ========================================================================
    # ЭКСПЕРИМЕНТ 1: Шум "соль и перец"
    # ========================================================================
    print("\n" + "="*60)
    print("ЭКСПЕРИМЕНТ 1: Шум 'соль и перец'")
    print("="*60)
    
    noisy_sp = add_salt_pepper_noise(image, salt_prob=0.03, pepper_prob=0.03)
    
    # Применяем фильтры
    median_sp = median_filter(noisy_sp, kernel_size=5)
    gaussian_sp = gaussian_filter(noisy_sp, kernel_size=5)
    bilateral_sp = bilateral_filter(noisy_sp, d=9, sigma_color=75, sigma_space=75)
    
    # Метрики
    print(f"\nPSNR зашумлённого: {calculate_psnr(image, noisy_sp):.2f} дБ")
    print(f"PSNR медианный:    {calculate_psnr(image, median_sp):.2f} дБ")
    print(f"PSNR Гаусс:        {calculate_psnr(image, gaussian_sp):.2f} дБ")
    print(f"PSNR двусторонний: {calculate_psnr(image, bilateral_sp):.2f} дБ")
    
    print(f"\nSSIM зашумлённого: {calculate_ssim(image, noisy_sp):.3f}")
    print(f"SSIM медианный:    {calculate_ssim(image, median_sp):.3f}")
    print(f"SSIM Гаусс:        {calculate_ssim(image, gaussian_sp):.3f}")
    print(f"SSIM двусторонний: {calculate_ssim(image, bilateral_sp):.3f}")
    
    # Визуализация
    visualize_denoising(image, noisy_sp, median_sp, gaussian_sp, bilateral_sp,
                       'соль и перец', save_path='denoising_salt_pepper.png')
    
    # Сравнение размеров ядра
    visualize_kernel_comparison(image, noisy_sp, 'соль и перец',
                               save_path='kernel_comparison_sp.png')
    
    # ========================================================================
    # ЭКСПЕРИМЕНТ 2: Гауссов шум
    # ========================================================================
    print("\n" + "="*60)
    print("ЭКСПЕРИМЕНТ 2: Гауссов шум")
    print("="*60)
    
    noisy_gauss = add_gaussian_noise(image, mean=0, sigma=25)
    
    # Применяем фильтры
    median_gauss = median_filter(noisy_gauss, kernel_size=5)
    gaussian_gauss = gaussian_filter(noisy_gauss, kernel_size=5)
    bilateral_gauss = bilateral_filter(noisy_gauss, d=9, sigma_color=75, sigma_space=75)
    
    # Метрики
    print(f"\nPSNR зашумлённого: {calculate_psnr(image, noisy_gauss):.2f} дБ")
    print(f"PSNR медианный:    {calculate_psnr(image, median_gauss):.2f} дБ")
    print(f"PSNR Гаусс:        {calculate_psnr(image, gaussian_gauss):.2f} дБ")
    print(f"PSNR двусторонний: {calculate_psnr(image, bilateral_gauss):.2f} дБ")
    
    print(f"\nSSIM зашумлённого: {calculate_ssim(image, noisy_gauss):.3f}")
    print(f"SSIM медианный:    {calculate_ssim(image, median_gauss):.3f}")
    print(f"SSIM Гаусс:        {calculate_ssim(image, gaussian_gauss):.3f}")
    print(f"SSIM двусторонний: {calculate_ssim(image, bilateral_gauss):.3f}")
    
    # Визуализация
    visualize_denoising(image, noisy_gauss, median_gauss, gaussian_gauss, bilateral_gauss,
                       'гауссов шум', save_path='denoising_gaussian.png')
    
    print("\n[Denoising] Готово! Все результаты сохранены.")


if __name__ == '__main__':
    main()