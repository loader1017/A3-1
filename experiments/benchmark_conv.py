"""[보너스 1] 가우시안 블러 속도 비교: 이중 for문 / 벡터화 / OpenCV."""
import time

import cv2
import numpy as np

from common import load_dataset, write_csv
from scanner.convolution import blur_loop, blur_vectorized


def timed(func, repeat):
    best, out = float("inf"), None
    for _ in range(repeat):
        start = time.perf_counter()
        out = func()
        best = min(best, time.perf_counter() - start)
    return best, out


def main():
    gray = cv2.cvtColor(load_dataset()[4]["image"], cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (300, 400), interpolation=cv2.INTER_AREA)
    rows = []
    for size in (3, 7, 15):
        loop, a = timed(lambda: blur_loop(gray, size), 2)
        vec, b = timed(lambda: blur_vectorized(gray, size), 7)
        ocv, c = timed(lambda: cv2.GaussianBlur(gray, (size, size), 0), 20)
        rows.append([size, "%.1f" % (loop * 1e3), "%.2f" % (vec * 1e3), "%.3f" % (ocv * 1e3),
                     "%.0f" % (loop / vec), int(np.abs(a.astype(int) - b).max()),
                     int(np.abs(b.astype(int) - c).max())])
        print(*rows[-1], sep="\t")
    write_csv("benchmark_conv.csv", ["커널", "for문(ms)", "벡터화(ms)", "OpenCV(ms)",
                                     "벡터화 배속", "for문-벡터화 최대 차이", "벡터화-OpenCV 최대 차이"], rows)


if __name__ == "__main__":
    main()
