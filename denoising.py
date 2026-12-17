"""
Разработка и сравнение фильтров шумоподавления.
Методы: медианный фильтр, фильтр Гаусса, двусторонний фильтр.
Типы шума: "соль и перец", гауссов шум.
"""

import os
import glob
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use(os.environ.get('MPLBACKEND', 'Agg'))
import matplotlib.pyplot as plt


# ============================================================================
# БЛОК 1: Добавление шума (отвечает Студент А)
# ============================================================================

def add_salt_pepper_noise(image: np.ndarray, salt_prob: float = 0.02,
                          pepper_prob: float = 0.02) -> np.ndarray:
    """Добавляет импульсный шум "соль и перец"."""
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
    """Добавляет гауссов шум."""
    noisy = image.copy().astype(np.float32)
    noise = np.random.normal(mean, sigma, noisy.shape)
    noisy = noisy + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


# ============================================================================
# БЛОК 2: Фильтры шумоподавления (отвечает Студент Б)
# ============================================================================

def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Медианный фильтр – нелинейный; хорошо убирает шум "соль и перец"."""
    return cv2.medianBlur(image, kernel_size)


def gaussian_filter(image: np.ndarray, kernel_size: int = 5,
                    sigma: float = 0) -> np.ndarray:
    """Фильтр Гаусса – линейный; хорошо убирает гауссов шум, размывает границы."""
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


def bilateral_filter(image: np.ndarray, d: int = 9,
                     sigma_color: float = 75,
                     sigma_space: float = 75) -> np.ndarray:
    """Двусторонний фильтр – сглаживает, стараясь сохранить границы."""
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


# ============================================================================
# БЛОК 3: Метрики качества (отвечает Студент А)
# ============================================================================

def calculate_psnr(original: np.ndarray, processed: np.ndarray) -> float:
    """PSNR – отношение сигнал/шум в дБ (чем выше, тем лучше)."""
    mse = np.mean((original.astype(np.float32) - processed.astype(np.float32)) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10((255.0 ** 2) / mse)


def calculate_ssim(original: np.ndarray, processed: np.ndarray) -> float:
    """SSIM – индекс структурного сходства (1 = идентичные изображения)."""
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
    return float(np.mean(ssim_map))


def measure_time_ms(func, *args, repeats: int = 20) -> float:
    """Среднее время одного вызова фильтра в миллисекундах."""
    t0 = time.perf_counter()
    for _ in range(repeats):
        func(*args)
    return (time.perf_counter() - t0) / repeats * 1000


# ============================================================================
# БЛОК 4: Визуализация (отвечает Студент Б)
# ============================================================================

def visualize_denoising(original, noisy, median_result, gaussian_result,
                        bilateral_result, noise_type: str, save_path: str = None):
    """Визуализирует результаты шумоподавления."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Оригинал', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f'Зашумлённое ({noise_type})\n'
                         f'PSNR={calculate_psnr(original, noisy):.2f}, '
                         f'SSIM={calculate_ssim(original, noisy):.3f}', fontsize=12)
    axes[0, 1].axis('off')

    for ax, res, name in ((axes[0, 2], median_result, 'Медианный фильтр'),
                          (axes[1, 0], gaussian_result, 'Фильтр Гаусса'),
                          (axes[1, 1], bilateral_result, 'Двусторонний фильтр')):
        ax.imshow(cv2.cvtColor(res, cv2.COLOR_BGR2RGB))
        ax.set_title(f'{name}\nPSNR={calculate_psnr(original, res):.2f}, '
                     f'SSIM={calculate_ssim(original, res):.3f}', fontsize=12)
        ax.axis('off')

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


def visualize_kernel_comparison(image, noisy, noise_type: str, save_path: str = None):
    """Влияние размера ядра на результат (медианный и Гаусс)."""
    kernel_sizes = [3, 5, 7, 9]
    fig, axes = plt.subplots(2, len(kernel_sizes) + 1, figsize=(20, 10))

    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Оригинал', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    axes[1, 0].imshow(cv2.cvtColor(noisy, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title('Зашумлённое', fontsize=12)
    axes[1, 0].axis('off')

    for i, k in enumerate(kernel_sizes):
        result = median_filter(noisy, k)
        axes[0, i + 1].imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        axes[0, i + 1].set_title(f'Медианный k={k}\nPSNR={calculate_psnr(image, result):.2f}', fontsize=11)
        axes[0, i + 1].axis('off')

        result_g = gaussian_filter(noisy, k)
        axes[1, i + 1].imshow(cv2.cvtColor(result_g, cv2.COLOR_BGR2RGB))
        axes[1, i + 1].set_title(f'Гаусс k={k}\nPSNR={calculate_psnr(image, result_g):.2f}', fontsize=11)
        axes[1, i + 1].axis('off')

    plt.suptitle(f'Влияние размера ядра ({noise_type})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ============================================================================
# БЛОК 5: Запуск и эксперименты (совместная работа)
# ============================================================================

def print_metrics(image, noisy, median_r, gauss_r, bilat_r):
    print(f"\nPSNR зашумлённого: {calculate_psnr(image, noisy):.2f} дБ")
    print(f"PSNR медианный:    {calculate_psnr(image, median_r):.2f} дБ")
    print(f"PSNR Гаусс:        {calculate_psnr(image, gauss_r):.2f} дБ")
    print(f"PSNR двусторонний: {calculate_psnr(image, bilat_r):.2f} дБ")
    print(f"\nSSIM зашумлённого: {calculate_ssim(image, noisy):.3f}")
    print(f"SSIM медианный:    {calculate_ssim(image, median_r):.3f}")
    print(f"SSIM Гаусс:        {calculate_ssim(image, gauss_r):.3f}")
    print(f"SSIM двусторонний: {calculate_ssim(image, bilat_r):.3f}")


def print_kernel_sweep(image, noisy, label: str):
    """Таблица PSNR/SSIM для размеров ядра 3, 5, 7, 9."""
    print(f"\nВлияние размера ядра ({label}): PSNR дБ / SSIM")
    print("   k | медианный      | Гаусс          | двусторонний (d=k)")
    for k in (3, 5, 7, 9):
        row = []
        for res in (median_filter(noisy, k), gaussian_filter(noisy, k),
                    bilateral_filter(noisy, k, 75, 75)):
            row.append(f"{calculate_psnr(image, res):5.2f} / {calculate_ssim(image, res):.3f}")
        print(f"  {k:2d} | " + " | ".join(row))


def print_times(noisy):
    print("\nВремя одного вызова, мс (ядро 5 / d=9):")
    print(f"  медианный:    {measure_time_ms(median_filter, noisy, 5):.2f}")
    print(f"  Гаусс:        {measure_time_ms(gaussian_filter, noisy, 5):.2f}")
    print(f"  двусторонний: {measure_time_ms(bilateral_filter, noisy, 9, 75, 75):.2f}")


def main():
    np.random.seed(42)   # воспроизводимость: те же шумовые реализации при каждом запуске
    OUT = os.environ.get('OUT_DIR', '.')
    image_files = glob.glob('dataset/**/*.jpg', recursive=True)
    if len(image_files) == 0:
        print("[!] Изображения не найдены в папке dataset/")
        return

    image_path = image_files[0]
    image = cv2.imread(image_path)
    if image is None:
        print(f"[!] Не удалось прочитать: {image_path}")
        return
    print(f"[Denoising] Исходное изображение: {image_path}")
    print(f"[Denoising] Размер: {image.shape}")

    # ЭКСПЕРИМЕНТ 1: шум "соль и перец"
    print("\n" + "=" * 60 + "\nЭКСПЕРИМЕНТ 1: Шум 'соль и перец'\n" + "=" * 60)
    noisy_sp = add_salt_pepper_noise(image, salt_prob=0.03, pepper_prob=0.03)
    median_sp = median_filter(noisy_sp, kernel_size=5)
    gaussian_sp = gaussian_filter(noisy_sp, kernel_size=5)
    bilateral_sp = bilateral_filter(noisy_sp, d=9, sigma_color=75, sigma_space=75)
    print_metrics(image, noisy_sp, median_sp, gaussian_sp, bilateral_sp)
    visualize_denoising(image, noisy_sp, median_sp, gaussian_sp, bilateral_sp,
                        'соль и перец', save_path=f'{OUT}/denoising_salt_pepper.png')
    visualize_kernel_comparison(image, noisy_sp, 'соль и перец',
                                save_path=f'{OUT}/kernel_comparison_sp.png')
    print_kernel_sweep(image, noisy_sp, 'соль и перец')

    # ЭКСПЕРИМЕНТ 2: гауссов шум
    print("\n" + "=" * 60 + "\nЭКСПЕРИМЕНТ 2: Гауссов шум\n" + "=" * 60)
    noisy_gauss = add_gaussian_noise(image, mean=0, sigma=25)
    median_gauss = median_filter(noisy_gauss, kernel_size=5)
    gaussian_gauss = gaussian_filter(noisy_gauss, kernel_size=5)
    bilateral_gauss = bilateral_filter(noisy_gauss, d=9, sigma_color=75, sigma_space=75)
    print_metrics(image, noisy_gauss, median_gauss, gaussian_gauss, bilateral_gauss)
    visualize_denoising(image, noisy_gauss, median_gauss, gaussian_gauss, bilateral_gauss,
                        'гауссов шум', save_path=f'{OUT}/denoising_gaussian.png')
    visualize_kernel_comparison(image, noisy_gauss, 'гауссов шум',
                                save_path=f'{OUT}/kernel_comparison_gauss.png')
    print_kernel_sweep(image, noisy_gauss, 'гауссов шум')

    print_times(noisy_gauss)
    print("\n[Denoising] Готово! Все результаты сохранены.")


if __name__ == '__main__':
    main()
