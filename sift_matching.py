"""
SIFT/ORB — Сопоставление изображений и построение панорамы.
Детекция ключевых точек, матчинг (crossCheck и тест Лоу), RANSAC, сшивка панорамы,
сравнение SIFT и ORB по числу точек, совпадений, inliers и времени.
"""

import os
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use(os.environ.get('MPLBACKEND', 'Agg'))
import matplotlib.pyplot as plt
from typing import Tuple, List


# ============================================================================
# БЛОК 1: Детекция ключевых точек и дескрипторов (Студент А)
# ============================================================================

def detect_sift(image):
    sift = cv2.SIFT_create()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return sift.detectAndCompute(gray, None)


def detect_orb(image, max_features: int = 1000):
    orb = cv2.ORB_create(nfeatures=max_features)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return orb.detectAndCompute(gray, None)


# ============================================================================
# БЛОК 2: Матчинг дескрипторов (Студент Б)
# ============================================================================

def match_descriptors_bf(desc1, desc2, use_sift: bool = True):
    """Brute-Force с перекрёстной проверкой (crossCheck)."""
    norm_type = cv2.NORM_L2 if use_sift else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm_type, crossCheck=True)
    matches = bf.match(desc1, desc2)
    return sorted(matches, key=lambda x: x.distance)


def match_descriptors_ratio(desc1, desc2, use_sift: bool = True, ratio: float = 0.75):
    """Brute-Force kNN (k=2) и тест Лоу: оставляем пару, если лучший кандидат
    заметно ближе второго. Работает и для SIFT (L2), и для ORB (Хэмминг)."""
    norm_type = cv2.NORM_L2 if use_sift else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm_type)
    knn = bf.knnMatch(desc1, desc2, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    return sorted(good, key=lambda x: x.distance)


def match_descriptors_flann(desc1, desc2):
    """FLANN + тест Лоу (только для float-дескрипторов SIFT)."""
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matches = flann.knnMatch(desc1, desc2, k=2)
    return [m for m, n in matches if m.distance < 0.75 * n.distance]


# ============================================================================
# БЛОК 3: RANSAC и гомография (Студент А)
# ============================================================================

def find_homography_ransac(keypoints1, keypoints2, matches, ransac_threshold: float = 5.0):
    if len(matches) < 4:
        raise ValueError("Недостаточно совпадений для вычисления гомографии")
    src_pts = np.float32([keypoints1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_threshold)
    if H is None:
        raise ValueError("RANSAC не нашёл гомографию")
    inliers = [m for i, m in enumerate(matches) if mask[i]]
    return H, inliers


# ============================================================================
# БЛОК 4: Построение панорамы (Студент Б)
# ============================================================================

def stitch_panorama(image1, image2, H, blend: bool = True):
    """Сшивает кадры. H переводит точки image1 в систему координат image2.
    Опорным кадром служит image2; image1 приводится к нему гомографией.
    В зоне перекрытия при blend=True яркость смешивается с весами,
    пропорциональными расстоянию до края кадра (убирает видимый шов)."""
    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]
    corners1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
    corners2 = cv2.perspectiveTransform(corners1, H)
    corners = np.concatenate((corners2, np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)))
    [x_min, y_min] = np.int32(corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(corners.max(axis=0).ravel() + 0.5)
    t = [-x_min, -y_min]
    H_t = np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]])
    size = (x_max - x_min, y_max - y_min)
    warped = cv2.warpPerspective(image1, H_t @ H, size)
    base = np.zeros_like(warped)
    base[t[1]:t[1] + h2, t[0]:t[0] + w2] = image2
    if not blend:
        result = warped.copy()
        result[t[1]:t[1] + h2, t[0]:t[0] + w2] = image2
        return result
    m1 = cv2.warpPerspective(np.full((h1, w1), 255, np.uint8), H_t @ H, size) > 0
    m2 = np.zeros(size[::-1], bool)
    m2[t[1]:t[1] + h2, t[0]:t[0] + w2] = True
    w_a = cv2.distanceTransform(m1.astype(np.uint8), cv2.DIST_L2, 3)
    w_b = cv2.distanceTransform(m2.astype(np.uint8), cv2.DIST_L2, 3)
    tot = w_a + w_b
    tot[tot == 0] = 1
    out = (warped * (w_a / tot)[..., None] + base * (w_b / tot)[..., None])
    return out.astype(np.uint8)


# ============================================================================
# БЛОК 5: Визуализация (совместная работа)
# ============================================================================

def visualize_keypoints(image, keypoints, title='Keypoints', save_path=None):
    img = cv2.drawKeypoints(image, keypoints, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    plt.figure(figsize=(10, 8))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('off')
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def _draw(image1, kp1, image2, kp2, matches, title, save_path, color=None, figsize=(20, 8)):
    kw = dict(flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    if color is not None:
        kw['matchColor'] = color
    img = cv2.drawMatches(image1, kp1, image2, kp2, matches, None, **kw)
    plt.figure(figsize=figsize)
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('off')
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def visualize_matches(image1, kp1, image2, kp2, matches, title='Matches',
                      max_matches: int = 50, save_path=None):
    shown = matches[:max_matches]
    _draw(image1, kp1, image2, kp2, shown, f'{title} ({len(shown)} matches)', save_path)


def visualize_inliers(image1, kp1, image2, kp2, inliers, title='Inliers after RANSAC', save_path=None):
    _draw(image1, kp1, image2, kp2, inliers, f'{title} ({len(inliers)} inliers)',
          save_path, color=(0, 255, 0))


# ============================================================================
# БЛОК 6: Сравнение SIFT и ORB (Студент А)
# ============================================================================

def run_pipeline(image1, image2, use_sift: bool, repeats: int = 5):
    """Детекция + сопоставление + RANSAC. Возвращает статистику и данные для рисунков."""
    detect = detect_sift if use_sift else detect_orb
    # время детекции на двух кадрах и сопоставления (среднее по repeats запускам)
    t_det, t_match = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        kp1, d1 = detect(image1)
        kp2, d2 = detect(image2)
        t1 = time.perf_counter()
        ratio_m = match_descriptors_ratio(d1, d2, use_sift)
        t2 = time.perf_counter()
        t_det.append(t1 - t0)
        t_match.append(t2 - t1)
    cross_m = match_descriptors_bf(d1, d2, use_sift)

    stats = dict(kp1=len(kp1), kp2=len(kp2), cross=len(cross_m), ratio=len(ratio_m),
                 t_det=float(np.mean(t_det)), t_match=float(np.mean(t_match)))
    for name, ms in (('cross', cross_m), ('ratio', ratio_m)):
        try:
            H, inl = find_homography_ransac(kp1, kp2, ms)
        except ValueError:
            H, inl = None, []
        stats[f'inl_{name}'] = len(inl)
        stats[f'H_{name}'] = H
        stats[f'inliers_{name}'] = inl
    return dict(stats=stats, kp1=kp1, kp2=kp2, cross=cross_m, ratio=ratio_m)


def compare_sift_orb(image1, image2, res_sift, res_orb, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    for col, (name, r) in enumerate((('SIFT', res_sift), ('ORB', res_orb))):
        img = cv2.drawKeypoints(image1, r['kp1'], None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        axes[0, col].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(f"{name}: {r['stats']['kp1']} keypoints", fontsize=12)
        axes[0, col].axis('off')
        inl = r['stats']['inliers_ratio']
        img = cv2.drawMatches(image1, r['kp1'], image2, r['kp2'], inl[:100], None,
                              matchColor=(0, 255, 0),
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        axes[1, col].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[1, col].set_title(f"{name}: {r['stats']['ratio']} matches (ratio test), "
                               f"{len(inl)} inliers after RANSAC", fontsize=12)
        axes[1, col].axis('off')
    plt.suptitle('Сравнение SIFT и ORB', fontsize=16, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ============================================================================
# БЛОК 7: Запуск
# ============================================================================

def main():
    IMAGE1_PATH = 'sift_images/pano1.jpg'
    IMAGE2_PATH = 'sift_images/pano2.jpg'
    OUT = os.environ.get('OUT_DIR', '.')
    image1, image2 = cv2.imread(IMAGE1_PATH), cv2.imread(IMAGE2_PATH)
    if image1 is None or image2 is None:
        print('[!] Не удалось загрузить изображения.'); return
    print(f"[SIFT] Изображение 1: {image1.shape}, Изображение 2: {image2.shape}")

    rs = run_pipeline(image1, image2, True)
    ro = run_pipeline(image1, image2, False)
    for name, r in (('SIFT', rs), ('ORB', ro)):
        s = r['stats']
        print(f"[{name}] точек: img1={s['kp1']}, img2={s['kp2']}; crossCheck={s['cross']} "
              f"(inliers {s['inl_cross']}); тест Лоу={s['ratio']} (inliers {s['inl_ratio']}); "
              f"время: детекция {s['t_det']*1000:.1f} мс, сопоставление {s['t_match']*1000:.1f} мс")

    visualize_keypoints(image1, rs['kp1'], 'SIFT Keypoints - Image 1', f'{OUT}/sift_keypoints_img1.png')
    visualize_matches(image1, rs['kp1'], image2, rs['kp2'], rs['cross'],
                      'SIFT Matches (Brute-Force, crossCheck)', 50, f'{OUT}/sift_matches.png')
    visualize_matches(image1, rs['kp1'], image2, rs['kp2'], rs['ratio'],
                      'SIFT Matches (тест Лоу 0.75)', 50, f'{OUT}/sift_matches_ratio.png')
    visualize_inliers(image1, rs['kp1'], image2, rs['kp2'], rs['stats']['inliers_ratio'],
                      'Inliers after RANSAC (SIFT)', f'{OUT}/sift_inliers.png')

    H = rs['stats']['H_ratio']
    if H is not None:
        # опорный кадр – первый: переводим второй в его систему координат (H^-1)
        H_inv = np.linalg.inv(H)
        H_inv /= H_inv[2, 2]
        panorama = stitch_panorama(image2, image1, H_inv)
        plt.figure(figsize=(15, 8))
        plt.imshow(cv2.cvtColor(panorama, cv2.COLOR_BGR2RGB))
        plt.title('Panorama (SIFT + тест Лоу + RANSAC)', fontsize=14, fontweight='bold')
        plt.axis('off')
        plt.savefig(f'{OUT}/panorama.png', dpi=150, bbox_inches='tight')
        plt.show()
        cv2.imwrite(f'{OUT}/panorama_raw.jpg', panorama)
        print('[SIFT] H =\n', np.round(H, 4))
    compare_sift_orb(image1, image2, rs, ro, f'{OUT}/sift_vs_orb.png')
    print('[SIFT] Готово.')


if __name__ == '__main__':
    main()
