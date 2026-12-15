"""
SIFT/ORB — Сопоставление изображений и построение панорамы.
Демонстрация: детекция ключевых точек, матчинг, RANSAC, сшивка панорамы.
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List


# ============================================================================
# БЛОК 1: Детекция ключевых точек и дескрипторов (отвечает Студент А)
# ============================================================================

def detect_sift(image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
    """
    Детектирует ключевые точки и вычисляет SIFT-дескрипторы.
    SIFT инвариантен к масштабу, повороту и освещению.
    """
    # Создаем SIFT детектор
    sift = cv2.SIFT_create()
    
    # Переводим в оттенки серого (SIFT работает с grayscale)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Детектируем ключевые точки и вычисляем дескрипторы
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    
    return keypoints, descriptors


def detect_orb(image: np.ndarray, max_features: int = 1000) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
    """
    Детектирует ключевые точки и вычисляет ORB-дескрипторы.
    ORB — быстрый бесплатный аналог SIFT.
    """
    orb = cv2.ORB_create(nfeatures=max_features)
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    
    return keypoints, descriptors


# ============================================================================
# БЛОК 2: Матчинг дескрипторов (отвечает Студент Б)
# ============================================================================

def match_descriptors_bf(desc1: np.ndarray, desc2: np.ndarray, 
                         use_sift: bool = True) -> List[cv2.DMatch]:
    """
    Сопоставление дескрипторов методом Brute-Force.
    """
    # Для SIFT используем L2 расстояние, для ORB — Hamming
    if use_sift:
        norm_type = cv2.NORM_L2
    else:
        norm_type = cv2.NORM_HAMMING
    
    bf = cv2.BFMatcher(norm_type, crossCheck=True)
    matches = bf.match(desc1, desc2)
    
    # Сортируем по расстоянию (меньше = лучше)
    matches = sorted(matches, key=lambda x: x.distance)
    
    return matches


def match_descriptors_flann(desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]:
    """
    Сопоставление дескрипторов методом FLANN (быстрее для больших баз).
    """
    # Параметры для SIFT
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(desc1, desc2, k=2)
    
    # Применяем тест Лоу (Lowe's ratio test) для фильтрации
    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)
    
    return good_matches


# ============================================================================
# БЛОК 3: RANSAC и гомография (отвечает Студент А)
# ============================================================================

def find_homography_ransac(keypoints1: List[cv2.KeyPoint], 
                           keypoints2: List[cv2.KeyPoint],
                           matches: List[cv2.DMatch],
                           ransac_threshold: float = 5.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Находит гомографию между двумя изображениями с помощью RANSAC.
    RANSAC отфильтровывает ложные совпадения (выбросы).
    """
    if len(matches) < 4:
        raise ValueError("Недостаточно совпадений для вычисления гомографии")
    
    # Извлекаем координаты точек
    src_pts = np.float32([keypoints1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    
    # Вычисляем гомографию с RANSAC
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_threshold)
    
    # Фильтруем совпадения по маске
    inliers = [m for i, m in enumerate(matches) if mask[i]]
    
    return H, inliers


# ============================================================================
# БЛОК 4: Построение панорамы (отвечает Студент Б)
# ============================================================================

def stitch_panorama(image1: np.ndarray, image2: np.ndarray, 
                    H: np.ndarray) -> np.ndarray:
    """
    Сшивает два изображения в панораму используя гомографию.
    """
    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]
    
    # Вычисляем углы первого изображения после трансформации
    corners1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
    corners2 = cv2.perspectiveTransform(corners1, H)
    
    # Находим границы результирующего изображения
    corners = np.concatenate((corners2, np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)))
    [x_min, y_min] = np.int32(corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(corners.max(axis=0).ravel() + 0.5)
    
    # Смещение для положительной области
    t = [-x_min, -y_min]
    H_t = np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]])
    
    # Трансформируем первое изображение
    result = cv2.warpPerspective(image1, H_t @ H, (x_max - x_min, y_max - y_min))
    
    # Вставляем второе изображение
    result[t[1]:t[1]+h2, t[0]:t[0]+w2] = image2
    
    return result


# ============================================================================
# БЛОК 5: Визуализация (совместная работа)
# ============================================================================

def visualize_keypoints(image: np.ndarray, keypoints: List[cv2.KeyPoint], 
                        title: str = 'Keypoints', save_path: str = None):
    """Визуализирует ключевые точки на изображении."""
    img_with_kp = cv2.drawKeypoints(image, keypoints, None, 
                                     flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    img_rgb = cv2.cvtColor(img_with_kp, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(img_rgb)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def visualize_matches(image1: np.ndarray, keypoints1: List[cv2.KeyPoint],
                      image2: np.ndarray, keypoints2: List[cv2.KeyPoint],
                      matches: List[cv2.DMatch], title: str = 'Matches',
                      max_matches: int = 50, save_path: str = None):
    """Визуализирует совпадения между двумя изображениями."""
    # Берем только лучшие совпадения для наглядности
    matches_to_draw = matches[:max_matches]
    
    img_matches = cv2.drawMatches(image1, keypoints1, image2, keypoints2,
                                   matches_to_draw, None,
                                   flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    img_rgb = cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(20, 8))
    plt.imshow(img_rgb)
    plt.title(f'{title} ({len(matches_to_draw)} matches)', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def visualize_inliers(image1: np.ndarray, keypoints1: List[cv2.KeyPoint],
                      image2: np.ndarray, keypoints2: List[cv2.KeyPoint],
                      inliers: List[cv2.DMatch], title: str = 'Inliers after RANSAC',
                      save_path: str = None):
    """Визуализирует только inliers после RANSAC."""
    img_matches = cv2.drawMatches(image1, keypoints1, image2, keypoints2,
                                   inliers, None,
                                   flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
                                   matchColor=(0, 255, 0))
    img_rgb = cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(20, 8))
    plt.imshow(img_rgb)
    plt.title(f'{title} ({len(inliers)} inliers)', fontsize=14, fontweight='bold')
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


# ============================================================================
# БЛОК 6: Сравнение SIFT и ORB (отвечает Студент А)
# ============================================================================

def compare_sift_orb(image1: np.ndarray, image2: np.ndarray, save_path: str = None):
    """Сравнивает результаты SIFT и ORB на одних и тех же изображениях."""
    # SIFT
    kp1_sift, desc1_sift = detect_sift(image1)
    kp2_sift, desc2_sift = detect_sift(image2)
    matches_sift = match_descriptors_bf(desc1_sift, desc2_sift, use_sift=True)
    
    # ORB
    kp1_orb, desc1_orb = detect_orb(image1)
    kp2_orb, desc2_orb = detect_orb(image2)
    matches_orb = match_descriptors_bf(desc1_orb, desc2_orb, use_sift=False)
    
    # Визуализация
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    
    # SIFT keypoints
    img1_sift = cv2.drawKeypoints(image1, kp1_sift, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    axes[0, 0].imshow(cv2.cvtColor(img1_sift, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title(f'SIFT: {len(kp1_sift)} keypoints', fontsize=12)
    axes[0, 0].axis('off')
    
    # ORB keypoints
    img1_orb = cv2.drawKeypoints(image1, kp1_orb, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    axes[0, 1].imshow(cv2.cvtColor(img1_orb, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title(f'ORB: {len(kp1_orb)} keypoints', fontsize=12)
    axes[0, 1].axis('off')
    
    # SIFT matches
    img_sift_matches = cv2.drawMatches(image1, kp1_sift, image2, kp2_sift,
                                        matches_sift[:50], None,
                                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    axes[1, 0].imshow(cv2.cvtColor(img_sift_matches, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f'SIFT matches: {len(matches_sift)}', fontsize=12)
    axes[1, 0].axis('off')
    
    # ORB matches
    img_orb_matches = cv2.drawMatches(image1, kp1_orb, image2, kp2_orb,
                                       matches_orb[:50], None,
                                       flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    axes[1, 1].imshow(cv2.cvtColor(img_orb_matches, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f'ORB matches: {len(matches_orb)}', fontsize=12)
    axes[1, 1].axis('off')
    
    plt.suptitle('Сравнение SIFT и ORB', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()
    
    return len(kp1_sift), len(kp1_orb), len(matches_sift), len(matches_orb)


# ============================================================================
# БЛОК 7: Запуск (демонстрация)
# ============================================================================

def main():
    # Пути к двум изображениям для сопоставления
    # Можно использовать два фото одного цветка из датасета
    IMAGE1_PATH = 'sift_images/house1.jpg'
    IMAGE2_PATH = 'sift_images/house2.jpg'
    
    # Проверяем, существуют ли файлы
    if not os.path.exists(IMAGE1_PATH) or not os.path.exists(IMAGE2_PATH):
        print(f"[!] Файлы {IMAGE1_PATH} и {IMAGE2_PATH} не найдены.")
        print("[!] Скопируйте два изображения в папку sift_images/ с именами house1.jpg и house2.jpg")
        print("[!] Или измените пути в коде.")
        
        # Если файлов нет, берем первые два из датасета
        import glob
        files = glob.glob('dataset/**/*.jpg', recursive=True)
        if len(files) >= 2:
            IMAGE1_PATH = files[0]
            IMAGE2_PATH = files[1]
            print(f"\n[!] Используем: {IMAGE1_PATH} и {IMAGE2_PATH}")
        else:
            return
    
    # Загружаем изображения
    image1 = cv2.imread(IMAGE1_PATH)
    image2 = cv2.imread(IMAGE2_PATH)
    
    if image1 is None or image2 is None:
        print("[!] Не удалось загрузить изображения.")
        return
    
    print(f"[SIFT] Изображение 1: {image1.shape}, {IMAGE1_PATH}")
    print(f"[SIFT] Изображение 2: {image2.shape}, {IMAGE2_PATH}")
    
    # 1. Детекция SIFT
    print("\n[SIFT] Детектируем ключевые точки...")
    kp1, desc1 = detect_sift(image1)
    kp2, desc2 = detect_sift(image2)
    print(f"[SIFT] Найдено точек: img1={len(kp1)}, img2={len(kp2)}")
    
    # Визуализация ключевых точек
    visualize_keypoints(image1, kp1, 'SIFT Keypoints - Image 1', 'sift_keypoints_img1.png')
    
    # 2. Матчинг
    print("\n[SIFT] Сопоставление дескрипторов...")
    matches = match_descriptors_bf(desc1, desc2, use_sift=True)
    print(f"[SIFT] Найдено совпадений: {len(matches)}")
    
    # Визуализация совпадений
    visualize_matches(image1, kp1, image2, kp2, matches, 'SIFT Matches (Brute-Force)',
                     max_matches=50, save_path='sift_matches.png')
    
    # 3. RANSAC
    print("\n[SIFT] Применяем RANSAC для фильтрации выбросов...")
    try:
        H, inliers = find_homography_ransac(kp1, kp2, matches)
        print(f"[SIFT] Inliers после RANSAC: {len(inliers)} из {len(matches)}")
        
        # Визуализация inliers
        visualize_inliers(image1, kp1, image2, kp2, inliers, 'Inliers after RANSAC',
                         save_path='sift_inliers.png')
        
        # 4. Построение панорамы
        print("\n[SIFT] Строим панораму...")
        panorama = stitch_panorama(image1, image2, H)
        panorama_rgb = cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(15, 8))
        plt.imshow(panorama_rgb)
        plt.title('Panorama (SIFT + RANSAC)', fontsize=14, fontweight='bold')
        plt.axis('off')
        plt.savefig('panorama.png', dpi=150, bbox_inches='tight')
        plt.show()
        
    except ValueError as e:
        print(f"[!] Ошибка при вычислении гомографии: {e}")
    
    # 5. Сравнение SIFT и ORB
    print("\n[SIFT] Сравниваем SIFT и ORB...")
    kp1_s, kp1_o, matches_s, matches_o = compare_sift_orb(image1, image2, 'sift_vs_orb.png')
    
    print(f"\n[SIFT] Результаты сравнения:")
    print(f"  SIFT: {kp1_s} keypoints, {matches_s} matches")
    print(f"  ORB:  {kp1_o} keypoints, {matches_o} matches")
    
    print("\n[SIFT] Готово! Все результаты сохранены.")


if __name__ == '__main__':
    main()