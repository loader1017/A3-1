"""문서 검출 파이프라인: 전처리 -> Canny -> 윤곽선 -> 사각형 -> 투시 변환 -> 이진화.

두 가지 모드가 있다.
* fixed: 사용자가 정한 파라미터 한 벌로 한 번만 검출한다(트랙바 기본).
* auto : 여러 파라미터로 후보를 만들고 규칙 점수로 하나를 고른다.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from .geometry import intersect_lines, order_points, warp_document

DETECT_SIDE = 800  # 해상도가 달라도 커널 크기의 의미가 같도록 긴 변을 통일


@dataclass
class Params:
    blur: int = 7                # 가우시안 커널 크기(홀수)
    canny_low: int = 50
    canny_high: int = 150
    min_area: float = 0.10       # 화면 대비 최소 면적 비율
    epsilon: float = 0.02        # approxPolyDP 허용 오차(둘레 대비)
    # 규칙 스위치: experiments/param_study.py가 하나씩 켜며 효과를 잰다
    use_close: bool = True       # 닫힘 연산으로 끊긴 엣지 연결
    use_hull: bool = True        # 볼록 껍질로 오목하게 파인 윤곽 복구
    use_frame: bool = False      # 화면 테두리를 엣지로 간주해 잘린 문서를 닫음
    use_lines: bool = False      # 네 변의 연장선 교점으로 화면 밖 모서리 추정


@dataclass
class Detection:
    gray: np.ndarray
    blurred: np.ndarray
    edges: np.ndarray
    contours: List[np.ndarray] = field(default_factory=list)
    quad: Optional[np.ndarray] = None   # 원본 좌표계, 좌상-우상-우하-좌하
    scale: float = 1.0
    score: float = 0.0


def odd(value):
    """커널 크기는 중심 픽셀이 있어야 하므로 1 이상의 홀수로 맞춘다."""
    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1


def resize_for_detection(image):
    scale = min(1.0, DETECT_SIDE / float(max(image.shape[:2])))
    if scale == 1.0:
        return image.copy(), 1.0
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


def preprocess(image, blur):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    k = odd(blur)
    return gray, cv2.GaussianBlur(gray, (k, k), 0)


def detect_edges(blurred, low, high):
    low, high = sorted((int(low), int(high)))
    return cv2.Canny(blurred, low, high)


def find_contours(edges, params):
    """엣지 맵에서 면적 조건을 통과한 닫힌 윤곽선을 큰 순서로 돌려준다."""
    work = edges.copy()
    if params.use_close:
        work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if params.use_frame:
        cv2.rectangle(work, (0, 0), (work.shape[1] - 1, work.shape[0] - 1), 255, 1)
    contours = cv2.findContours(work, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if params.use_hull:
        contours = [cv2.convexHull(c) for c in contours]
    limit = params.min_area * edges.size
    kept = [c for c in contours if cv2.contourArea(c) >= limit]
    return sorted(kept, key=cv2.contourArea, reverse=True)


def approx_quad(contour, epsilon):
    """approxPolyDP 결과가 볼록 사각형이면 (4,2) 배열을, 아니면 None."""
    poly = cv2.approxPolyDP(contour, epsilon * cv2.arcLength(contour, True), True)
    if len(poly) == 4 and cv2.isContourConvex(poly):
        return poly.reshape(4, 2).astype(np.float32)
    return None


def line_quad(contour, shape):
    """화면 테두리에 닿지 않는 긴 변 4개를 연장해 만든 사각형.

    모서리가 화면 밖으로 잘렸거나 접히고 둥글어진 문서를 위한 규칙이다.
    """
    h, w = shape[:2]
    hull = cv2.convexHull(contour)
    poly = cv2.approxPolyDP(hull, 0.008 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if len(poly) < 4:
        return None
    margin = 4
    sides = []
    for i in range(len(poly)):
        p, q = poly[i].astype(float), poly[(i + 1) % len(poly)].astype(float)
        on_frame = any((p[a] <= margin and q[a] <= margin) or
                       (p[a] >= m - 1 - margin and q[a] >= m - 1 - margin)
                       for a, m in ((0, w), (1, h)))
        if not on_frame:
            sides.append((np.linalg.norm(q - p), i, p, q))
    if len(sides) < 4:
        return None
    longest = sorted(sides, key=lambda s: -s[0])[:4]
    longest.sort(key=lambda s: s[1])            # 둘레 순서로 되돌린다
    corners = []
    for i in range(4):
        _, _, p1, p2 = longest[i]
        _, _, q1, q2 = longest[(i + 1) % 4]
        corner = intersect_lines(p1, p2, q1, q2)
        if corner is None:
            return None
        corners.append(corner)
    quad = np.array(corners, dtype=np.float32)
    # 교점이 지나치게 멀면 잘못 이은 것으로 본다
    if (quad[:, 0].min() < -0.35 * w or quad[:, 0].max() > 1.35 * w or
            quad[:, 1].min() < -0.35 * h or quad[:, 1].max() > 1.35 * h):
        return None
    return quad if cv2.isContourConvex(quad.reshape(-1, 1, 2)) else None


def detect_fixed(image, params=None):
    """파라미터 한 벌로 검출한다. 조건을 만족하는 가장 큰 사각형을 고른다."""
    params = params or Params()
    small, scale = resize_for_detection(image)
    gray, blurred = preprocess(small, params.blur)
    edges = detect_edges(blurred, params.canny_low, params.canny_high)
    contours = find_contours(edges, params)
    result = Detection(gray, blurred, edges, contours, None, scale)
    for contour in contours:
        quad = approx_quad(contour, params.epsilon)
        if quad is None and params.use_lines:
            quad = line_quad(contour, edges.shape)
        if quad is not None:
            result.quad = order_points(quad / scale)
            break
    return result


def paper_score(gray, quad):
    """사각형이 '주변보다 밝은 종이'처럼 보이는 정도를 (점수, 지지율)로 돌려준다.

    네 변을 따라 안쪽/바깥쪽 밝기를 비교해 안쪽이 12 이상 밝은 표본의 비율을
    지지율로 삼는다. 문서 안의 표는 안팎이 모두 흰색이라 지지율이 낮다.
    """
    h, w = gray.shape
    quad = order_points(quad)
    center = quad.mean(axis=0)
    supports = []
    t = np.linspace(0.05, 0.95, 40)[:, None]
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        d = (q - p) / max(np.linalg.norm(q - p), 1e-6)
        normal = np.array([-d[1], d[0]])
        if np.dot(center - p, normal) < 0:
            normal = -normal
        line = p + t * (q - p)
        inner, outer = line + 7 * normal, line - 7 * normal
        ok = np.ones(len(line), bool)
        for pts in (inner, outer):
            ok &= (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
        if ok.sum() < 8:       # 화면 안에서 거의 안 보이는 변은 근거가 없다
            continue
        a, b = inner[ok].astype(int), outer[ok].astype(int)
        diff = gray[a[:, 1], a[:, 0]].astype(int) - gray[b[:, 1], b[:, 0]].astype(int)
        supports.append(float(np.mean(diff > 12)))
    # 보이는 변이 3개 미만이거나, 근거 없는 변(대각선 등)이 섞이면 탈락
    if len(supports) < 3 or min(supports) < 0.25:
        return 0.0, 0.0
    support = float(np.mean(supports))
    area = cv2.contourArea(quad.astype(np.float32)) / float(h * w)
    return support * np.sqrt(min(area, 1.0)), support


AUTO_BLURS = (3, 7, 11)
AUTO_CANNY = ((20, 60), (50, 150), (100, 200), (150, 300))


def detect_auto(image, min_support=0.6):
    """12개 파라미터 조합의 후보를 모아 paper_score가 가장 높은 것을 고른다."""
    small, scale = resize_for_detection(image)
    best = None
    for blur in AUTO_BLURS:
        gray, blurred = preprocess(small, blur)
        for low, high in AUTO_CANNY:
            edges = detect_edges(blurred, low, high)
            current = Detection(gray, blurred, edges, [], None, scale)
            for frame in (False, True):
                params = Params(blur, low, high, use_frame=frame)
                contours = find_contours(edges, params)[:12]
                if not current.contours:
                    current.contours = contours
                for contour in contours:
                    quads = [approx_quad(contour, e) for e in (0.02, 0.05)]
                    quads.append(line_quad(contour, edges.shape))
                    for quad in quads:
                        if quad is None:
                            continue
                        score, support = paper_score(gray, quad)
                        if support >= min_support and score > current.score:
                            current.score = score
                            current.quad = order_points(quad / scale)
            if best is None or current.score > best.score:
                best = current
    return best


def binarize(warped, block_size=None, c=12):
    """적응형 이진화. 블록 크기를 주지 않으면 결과 크기에 비례해 정한다."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
    if block_size is None:
        block_size = max(15, min(gray.shape) // 20)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, max(3, odd(block_size)), c)


def draw_detection(image, detection):
    """원본 위에 후보 윤곽선(노랑)과 최종 사각형(빨강)을 그린다."""
    canvas = image.copy()
    thick = max(2, int(round(max(image.shape[:2]) / 350.0)))
    for contour in detection.contours[:5]:
        pts = np.round(contour / detection.scale).astype(np.int32)
        cv2.drawContours(canvas, [pts], -1, (0, 220, 255), max(1, thick // 2))
    if detection.quad is not None:
        quad = np.round(detection.quad).astype(np.int32)
        cv2.polylines(canvas, [quad.reshape(-1, 1, 2)], True, (0, 0, 255), thick)
        for name, (x, y) in zip(("TL", "TR", "BR", "BL"), quad):
            cv2.circle(canvas, (int(x), int(y)), thick * 3, (0, 0, 255), -1)
            tx = int(np.clip(x + 10, 5, image.shape[1] - 70))
            ty = int(np.clip(y - 10, 35, image.shape[0] - 10))
            cv2.putText(canvas, name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 0, 0), 3)
    return canvas


def scan(image, params=None, auto=False, auto_aspect=True):
    """검출부터 이진화까지 실행한다. (Detection, 컬러 결과, 이진 결과)를 반환."""
    detection = detect_auto(image) if auto else detect_fixed(image, params)
    if detection.quad is None:
        return detection, None, None
    warped, _ = warp_document(image, detection.quad, auto_aspect)
    return detection, warped, binarize(warped)
