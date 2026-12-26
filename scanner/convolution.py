"""[보너스 1] OpenCV 없이 NumPy만으로 구현한 가우시안 블러."""
import numpy as np


# OpenCV는 sigma를 생략하고 크기가 7 이하면 수식 대신 이 계수표를 쓴다
_SMALL = {1: [1.0], 3: [0.25, 0.5, 0.25], 5: [0.0625, 0.25, 0.375, 0.25, 0.0625],
          7: [0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125]}


def gaussian_kernel(size, sigma=0.0):
    """합이 1인 size x size 가우시안 커널. sigma<=0이면 OpenCV와 같은 규칙으로 정한다."""
    if size < 1 or size % 2 == 0:
        raise ValueError("커널 크기는 양의 홀수여야 합니다.")
    if sigma <= 0 and size in _SMALL:
        return np.outer(_SMALL[size], _SMALL[size])
    if sigma <= 0:
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    x = np.arange(size) - size // 2
    line = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    line /= line.sum()
    return np.outer(line, line)


def _pad(gray, r):
    # OpenCV 기본 경계 처리(BORDER_REFLECT_101)와 같은 방식
    return np.pad(gray.astype(np.float64), r, mode="reflect")


def _to_uint8(values):
    return np.clip(np.floor(values + 0.5), 0, 255).astype(np.uint8)


def blur_loop(gray, size, sigma=0.0):
    """이중 for문 버전: 픽셀마다 (주변 창과 커널의 내적)을 계산한다."""
    kernel = gaussian_kernel(size, sigma)
    padded = _pad(gray, size // 2)
    height, width = gray.shape
    out = np.empty((height, width))
    for y in range(height):
        for x in range(width):
            out[y, x] = np.sum(padded[y:y + size, x:x + size] * kernel)
    return _to_uint8(out)


def blur_vectorized(gray, size, sigma=0.0):
    """벡터화 버전: 커널 칸마다 이미지 전체를 밀어서 가중합한다.

    반복 횟수가 픽셀 수(H*W)가 아니라 커널 칸 수(size*size)로 줄어든다.
    """
    kernel = gaussian_kernel(size, sigma)
    padded = _pad(gray, size // 2)
    height, width = gray.shape
    out = np.zeros((height, width))
    for dy in range(size):
        for dx in range(size):
            out += kernel[dy, dx] * padded[dy:dy + height, dx:dx + width]
    return _to_uint8(out)
