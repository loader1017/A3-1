"""20장 전체 성능 평가: 결과 CSV, 조건별 성공률, 스캔 결과 이미지를 만든다."""
import os

import cv2
import numpy as np

from common import FIG, GROUPS, OUT, ROOT, judge, load_dataset, plt, save_figure, write_csv
from scanner.io_utils import write_image
from scanner.pipeline import binarize, draw_detection, scan


def tile(image, side=360):
    if image is None:
        canvas = np.full((side, side, 3), 45, np.uint8)
        cv2.putText(canvas, "NOT FOUND", (75, side // 2), 0, 1.1, (80, 80, 255), 2)
        return canvas
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    s = side / float(max(image.shape[:2]))
    small = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    canvas = np.full((side, side, 3), 45, np.uint8)
    y, x = (side - small.shape[0]) // 2, (side - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def main():
    data = load_dataset()
    records, table = [], {}
    for mode in ("fixed", "auto"):
        sheet = []
        for row in data:
            det, warped, binary = scan(row["image"], auto=(mode == "auto"))
            verdict, iou, error = judge(det.quad, row["truth"])
            records.append([mode, row["id"], row["file"], row["group"], verdict,
                            "%.3f" % iou, "" if np.isnan(error) else "%.3f" % error])
            table.setdefault((mode, row["group"]), []).append(verdict == "성공")
            cells = [tile(draw_detection(row["image"], det)), tile(binary)]
            color = {"성공": (0, 170, 0), "부분": (0, 160, 255)}.get(verdict, (0, 0, 220))
            label = {"성공": "OK", "부분": "PARTIAL", "오검출": "WRONG", "미검출": "MISS"}[verdict]
            pair = np.vstack([np.full((36, 720, 3), color, np.uint8), np.hstack(cells)])
            cv2.putText(pair, "%s %s" % (row["id"], label), (8, 26), 0, 0.85, (255, 255, 255), 2)
            sheet.append(pair)
            if mode == "auto" and binary is not None:
                write_image(os.path.join(OUT, "scans", row["id"] + "_scanned.png"), binary)
        grid = np.vstack([np.hstack(sheet[i:i + 4]) for i in range(0, 20, 4)])
        write_image(os.path.join(FIG, "results_%s.jpg" % mode), grid)
    write_csv("evaluation.csv", ["mode", "id", "file", "group", "verdict", "iou",
                                 "max_corner_error"], records)

    summary = []
    for mode in ("fixed", "auto"):
        total = []
        for group in GROUPS:
            hits = table[(mode, group)]
            total += hits
            summary.append([mode, group, len(hits), sum(hits), len(hits) - sum(hits),
                            "%.0f%%" % (100.0 * np.mean(hits))])
        summary.append([mode, "전체", len(total), sum(total), len(total) - sum(total),
                        "%.0f%%" % (100.0 * np.mean(total))])
    write_csv("summary.csv", ["mode", "조건", "테스트 수", "성공", "실패", "성공률"], summary)
    for line in records + summary:
        print(*line, sep="\t")

    # README용 단계별 그림
    fig, axes = plt.subplots(2, 5, figsize=(16, 7.5))
    for line, key in zip(axes, ("06", "15")):
        image = next(r for r in data if r["id"] == key)["image"]
        det, _, binary = scan(image)
        views = (image, det.blurred, det.edges, draw_detection(image, det), binary)
        titles = ("1 원본", "2 전처리(회색조+블러)", "3 Canny 엣지", "4 윤곽선/사각형", "5 변환+이진화")
        for ax, view, title in zip(line, views, titles):
            if view.ndim == 3:
                ax.imshow(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
            else:
                ax.imshow(view, cmap="gray", vmin=0, vmax=255)
            ax.set_title(title)
            ax.axis("off")
    fig.tight_layout()
    save_figure(fig, "pipeline_steps.png")

    # 전역 이진화와 적응형 이진화 비교(강한 그림자가 있는 13번)
    row = next(r for r in data if r["id"] == "13")
    _, warped, binary = scan(row["image"], auto=True)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 6))
    for ax, img, title in zip(axes, (gray, otsu, binarize(warped)),
                              ("투시 변환 결과", "전역 임계값(Otsu)", "적응형 이진화")):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    save_figure(fig, "binarization.png")


if __name__ == "__main__":
    main()
