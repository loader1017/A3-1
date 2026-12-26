"""실험 스크립트 공용 함수: 데이터 읽기, 채점, 그래프 글꼴."""
import csv
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scanner.geometry import order_points  # noqa: E402
from scanner.io_utils import read_image  # noqa: E402

OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
GROUPS = ["단순 배경 + 정면", "그림자 있음", "기울어짐", "복잡한 배경"]
MIN_IOU = 0.90          # 정답 영역과 90% 이상 겹치고
MAX_CORNER_ERROR = 0.05  # 가장 많이 틀린 모서리도 문서 대각선의 5% 이내

_installed = {f.name for f in font_manager.fontManager.ttflist}
for _name in ("Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic", "NanumGothic"):
    if _name in _installed:
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["axes.unicode_minus"] = False


def load_dataset():
    with open(os.path.join(ROOT, "data", "ground_truth.json"), encoding="utf-8") as f:
        truth = json.load(f)
    with open(os.path.join(ROOT, "data", "metadata.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["image"] = read_image(os.path.join(ROOT, "data", "images", row["file"]))
        quad = truth[row["id"]]
        row["truth"] = None if quad is None else np.array(quad, np.float32)
    return rows


def judge(quad, truth):
    """(판정, IoU, 최대 모서리 오차율). 판정은 성공/부분/오검출/미검출 중 하나."""
    if quad is None:
        return "미검출", 0.0, float("nan")
    if truth is None:                       # 20번: 정답이 하나로 정해지지 않음
        return "오검출", 0.0, float("nan")
    q, t = order_points(quad), order_points(truth)
    inter = cv2.intersectConvexConvex(q, t)[0]
    iou = inter / (cv2.contourArea(q) + cv2.contourArea(t) - inter)
    error = np.linalg.norm(q - t, axis=1).max() / np.linalg.norm(t[0] - t[2])
    if iou >= MIN_IOU and error <= MAX_CORNER_ERROR:
        return "성공", float(iou), float(error)
    return ("부분" if iou >= MIN_IOU else "오검출"), float(iou), float(error)


def save_figure(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=110, bbox_inches="tight")
    plt.close(fig)


def write_csv(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
