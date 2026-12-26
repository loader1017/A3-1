"""꼭짓점 정렬과 투시 변환.

정렬은 cv2/scipy/shapely 없이 NumPy 산술만으로 직접 구현했다.
이미지 좌표계는 y축이 아래로 향한다.
"""
import cv2
import numpy as np

A4_RATIO = 297.0 / 210.0


def order_points(points):
    """네 점을 [좌상, 우상, 우하, 좌하] 순서로 정렬한다.

    1) 무게중심에서 각 점까지의 각도(atan2)로 정렬하면 점들이 둘레를 따라
       한 방향으로 늘어선다. y축이 아래로 향하므로 각도 증가 = 화면상 시계 방향.
    2) 시계 방향 순서는 시작점만 다른 4가지가 가능하다. "윗변과 아랫변은
       왼쪽에서 오른쪽으로 향한다"는 성질을 이용해, 두 변이 수평(+x)에서
       벗어난 각도의 합이 가장 작은 시작점을 좌상으로 고른다.

    흔한 x+y / x-y 방식은 심하게 기운 문서에서 90도 돌아간 결과를 내거나
    같은 점을 두 번 고를 수 있어 쓰지 않았다.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) != 4:
        raise ValueError("꼭짓점은 정확히 4개여야 합니다.")
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cyclic = pts[np.argsort(angles)]

    best, best_cost = None, None
    for start in range(4):
        tl, tr, br, bl = np.roll(cyclic, -start, axis=0)
        top, bottom = tr - tl, br - bl
        cost = abs(np.arctan2(top[1], top[0])) + abs(np.arctan2(bottom[1], bottom[0]))
        if best_cost is None or cost < best_cost - 1e-9:
            best, best_cost = np.array([tl, tr, br, bl]), cost
    return best.astype(np.float32)


def distance(p, q):
    """두 점 사이 유클리드 거리."""
    return float(np.sqrt(np.sum((np.asarray(p, float) - np.asarray(q, float)) ** 2)))


def output_size(quad, max_side=2400):
    """[보너스 2] 마주 보는 변 길이의 평균으로 결과의 (가로, 세로)를 정한다."""
    tl, tr, br, bl = quad
    width = (distance(tl, tr) + distance(bl, br)) / 2
    height = (distance(tl, bl) + distance(tr, br)) / 2
    scale = min(1.0, max_side / max(width, height, 1.0))
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def warp_document(image, quad, auto_aspect=True):
    """quad 영역을 정면에서 본 직사각형으로 편다. (결과, 3x3 행렬)을 반환."""
    src = order_points(quad)
    width, height = output_size(src)
    if not auto_aspect:  # 비교용: 비율을 무시하고 A4 세로로 고정
        height = int(round(width * A4_RATIO))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                   dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, matrix, (width, height),
                                 flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(255, 255, 255))
    return warped, matrix


def intersect_lines(p1, p2, q1, q2):
    """직선 p1p2와 q1q2의 교점. 거의 평행하면 None."""
    p1, p2, q1, q2 = [np.asarray(v, float) for v in (p1, p2, q1, q2)]
    d1, d2, w = p2 - p1, q2 - q1, q1 - p1
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-3 * np.linalg.norm(d1) * np.linalg.norm(d2):
        return None
    t = (w[0] * d2[1] - w[1] * d2[0]) / cross
    return p1 + t * d1
