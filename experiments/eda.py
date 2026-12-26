"""히스토그램 EDA와 '어두울수록 엣지 검출이 어려운 이유' 실험."""
import cv2
import numpy as np

from common import judge, load_dataset, plt, save_figure, write_csv
from scanner.pipeline import (Params, detect_edges, detect_fixed, preprocess,
                              resize_for_detection)


def main():
    data = load_dataset()
    rows, hists = [], {"쉬움": [], "어려움": []}
    fig, axes = plt.subplots(4, 5, figsize=(18, 11))
    for ax, row in zip(axes.flat, data):
        gray = cv2.cvtColor(row["image"], cv2.COLOR_BGR2GRAY)
        hist = np.bincount(gray.ravel(), minlength=256) / gray.size
        hists[row["difficulty"]].append(hist)
        contrast = float("nan")
        if row["truth"] is not None:
            mask = np.zeros(gray.shape, np.uint8)
            cv2.fillConvexPoly(mask, np.round(row["truth"]).astype(np.int32), 255)
            if np.mean(mask == 0) > 0.01:          # 배경이 있을 때만 의미가 있다
                contrast = np.median(gray[mask > 0]) - np.median(gray[mask == 0])
        rows.append([row["id"], row["difficulty"], row["group"], "%.1f" % gray.mean(),
                     "%.1f" % gray.std(), "%.1f" % (100 * np.mean(gray < 64)),
                     "%.1f" % (100 * np.mean(gray > 192)),
                     "" if np.isnan(contrast) else "%.0f" % contrast])
        ax.fill_between(range(256), hist * 100,
                        color="#2a78d6" if row["difficulty"] == "쉬움" else "#eb6834")
        ax.set_title("%s %s  평균 %.0f, 표준편차 %.0f" % (row["id"], row["difficulty"],
                                                  gray.mean(), gray.std()), fontsize=10)
        ax.set_xlim(0, 255)
    fig.supxlabel("밝기(0=검정, 255=흰색)")
    fig.supylabel("픽셀 비율(%)")
    fig.tight_layout()
    save_figure(fig, "histograms_all.png")
    header = ["id", "difficulty", "group", "mean", "std", "dark_pct(<64)",
              "bright_pct(>192)", "paper_minus_background"]
    write_csv("eda.csv", header, rows)
    for r in rows:
        print(*r, sep="\t")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for name, color in (("쉬움", "#2a78d6"), ("어려움", "#eb6834")):
        mean = np.mean(hists[name], axis=0) * 100
        smooth = np.convolve(mean, np.ones(5) / 5, mode="same")
        ax.plot(smooth, color=color, lw=2, label="%s (%d장 평균)" % (name, len(hists[name])))
    ax.set(xlabel="밝기", ylabel="픽셀 비율(%)", title="쉬운 케이스와 어려운 케이스의 평균 히스토그램",
           xlim=(0, 255))
    ax.legend(frameon=False)
    save_figure(fig, "histogram_easy_vs_hard.png")

    # 같은 사진의 밝기만 줄여서 엣지가 얼마나 사라지는지 본다
    factors, results = (1.0, 0.7, 0.5, 0.35, 0.25, 0.15), []
    for factor in factors:
        edges_n, grads, hits = [], [], 0
        for row in data:
            dark = np.clip(row["image"] * factor, 0, 255).astype(np.uint8)
            small, _ = resize_for_detection(dark)
            _, blurred = preprocess(small, 7)
            gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
            grads.append(np.percentile(np.abs(gx) + np.abs(gy), 99))
            edges_n.append(100 * np.mean(detect_edges(blurred, 50, 150) > 0))
            hits += judge(detect_fixed(dark, Params()).quad, row["truth"])[0] == "성공"
        results.append([factor, "%.1f" % np.mean(grads), "%.2f" % np.mean(edges_n), hits])
    write_csv("darkness.csv", ["밝기 배율", "상위 1% 기울기 평균", "엣지 픽셀(%)", "성공(20장)"], results)
    for r in results:
        print(*r, sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    x = [str(f) for f in factors]
    for ax, col, title in ((axes[0], 2, "엣지로 검출된 픽셀 비율(%)"),
                           (axes[1], 3, "검출 성공(20장 중)")):
        bars = ax.bar(x, [float(r[col]) for r in results], color="#2a78d6", width=0.6)
        ax.bar_label(bars)
        ax.set(title=title, xlabel="밝기 배율")
    fig.tight_layout()
    save_figure(fig, "darkness.png")


if __name__ == "__main__":
    main()
