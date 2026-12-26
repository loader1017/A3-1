"""실패 케이스마다 파라미터를 바꿔 본 기록과 네 변의 밝기 대비를 남긴다."""
import cv2
import numpy as np

from common import judge, load_dataset, plt, save_figure, write_csv
from scanner.pipeline import Params, detect_auto, detect_fixed, preprocess, resize_for_detection

TRIES = [("기본 7/50/150", Params()),
         ("임계값 낮춤 7/20/60", Params(canny_low=20, canny_high=60)),
         ("임계값 높임 7/150/350", Params(canny_low=150, canny_high=350)),
         ("블러 강화 15/50/150", Params(blur=15)),
         ("블러 약화 3/50/150", Params(blur=3)),
         ("근사 오차 0.05", Params(epsilon=0.05)),
         ("변 연장 규칙", Params(use_lines=True))]


def side_contrast(gray, quad):
    """정답 네 변(위, 오른쪽, 아래, 왼쪽)의 안쪽-바깥쪽 밝기 차 중앙값."""
    out, center = [], quad.mean(axis=0)
    h, w = gray.shape
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        d = (q - p) / np.linalg.norm(q - p)
        n = np.array([-d[1], d[0]])
        n = n if np.dot(center - p, n) > 0 else -n
        line = p + np.linspace(0.05, 0.95, 60)[:, None] * (q - p)
        a, b = (line + 6 * n).astype(int), (line - 6 * n).astype(int)
        ok = np.all((np.minimum(a, b) >= 0) & (np.maximum(a, b) < (w, h)), axis=1)
        if ok.sum() < 6:
            out.append("화면 밖")
            continue
        a, b = a[ok], b[ok]
        diff = gray[a[:, 1], a[:, 0]].astype(int) - gray[b[:, 1], b[:, 0]].astype(int)
        out.append("%d" % np.median(diff))
    return out


def main():
    data = load_dataset()
    failed = [r for r in data if judge(detect_fixed(r["image"]).quad, r["truth"])[0] != "성공"]
    rows = []
    for row in failed:
        verdicts = [judge(detect_fixed(row["image"], p).quad, row["truth"])[0] for _, p in TRIES]
        verdicts.append(judge(detect_auto(row["image"]).quad, row["truth"])[0])
        small, scale = resize_for_detection(row["image"])
        gray, _ = preprocess(small, 3)
        contrast = ["-"] * 4 if row["truth"] is None else side_contrast(gray, row["truth"] * scale)
        rows.append([row["id"]] + verdicts + contrast)
        print(*rows[-1], sep="\t")
    write_csv("failure_attempts.csv", ["id"] + [n for n, _ in TRIES] +
              ["auto", "위 대비", "오른쪽 대비", "아래 대비", "왼쪽 대비"], rows)

    ids = ("07", "13", "10", "04")
    settings = (("7/20/60", Params(canny_low=20, canny_high=60)), ("7/50/150", Params()),
                ("7/150/350", Params(canny_low=150, canny_high=350)))
    fig, axes = plt.subplots(len(ids), 4, figsize=(15, 13))
    for r, key in enumerate(ids):
        row = next(d for d in data if d["id"] == key)
        axes[r, 0].imshow(cv2.cvtColor(row["image"], cv2.COLOR_BGR2RGB))
        axes[r, 0].set_title("%s번 원본" % key)
        for c, (name, params) in enumerate(settings, 1):
            det = detect_fixed(row["image"], params)
            axes[r, c].imshow(det.edges, cmap="gray")
            axes[r, c].set_title("Canny %s: %s" % (name, judge(det.quad, row["truth"])[0]))
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, "failure_edges.png")


if __name__ == "__main__":
    main()
