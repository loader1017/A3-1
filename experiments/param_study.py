"""파라미터 딜레마: 격자 탐색, 이미지 간 최적값 전이, 규칙 추가 실험."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import judge, load_dataset, plt, save_figure, write_csv
from scanner.pipeline import Params, detect_auto, detect_fixed

BLURS = (3, 5, 7, 9, 11, 15, 21)
CANNY = ((10, 30), (20, 60), (30, 90), (50, 150), (75, 200), (100, 250), (150, 350), (200, 450))


def main():
    data = load_dataset()
    combos = [(b, lo, hi) for b in BLURS for lo, hi in CANNY]

    def evaluate(combo):
        out = []
        for row in data:
            verdict, iou, _ = judge(detect_fixed(row["image"], Params(*combo)).quad, row["truth"])
            out.append((verdict == "성공", iou))
        return out

    with ThreadPoolExecutor(4) as pool:
        table = np.array(list(pool.map(evaluate, combos)))   # (조합, 이미지, [성공, IoU])
    ok, iou = table[:, :, 0].astype(bool), table[:, :, 1]
    counts = ok.sum(axis=1)
    write_csv("param_grid.csv", ["blur", "low", "high", "success"] + [r["id"] for r in data],
              [list(c) + [int(n)] + [int(v) for v in o] for c, n, o in zip(combos, counts, ok)])

    best = int(counts.argmax())
    print("최고 고정 파라미터", [combos[i] for i in np.flatnonzero(counts == counts.max())],
          "->", counts.max(), "/20")
    print("기본값(7,50,150) ->", counts[combos.index((7, 50, 150))], "/20")
    print("이미지마다 따로 고를 때(오라클) ->", int(ok.any(axis=0).sum()), "/20")
    print("모든 이미지에 성공한 조합 수:", int((counts == 20).sum()))
    rows = []
    for j, row in enumerate(data):
        k = np.flatnonzero(ok[:, j])
        top = int(iou[:, j].argmax())
        rows.append([row["id"], row["group"], len(k), "%.0f%%" % (100 * len(k) / len(combos)),
                     "/".join(map(str, combos[top])), "%.3f" % iou[top, j],
                     "O" if ok[best, j] else "X"])
        print(*rows[-1], sep="\t")
    write_csv("param_per_image.csv", ["id", "group", "성공 조합 수(56개 중)", "비율",
                                      "최적 blur/low/high", "그때의 IoU", "최고 고정값에서 성공"], rows)

    fig, ax = plt.subplots(figsize=(9, 5))
    grid = counts.reshape(len(BLURS), len(CANNY))
    im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=20)
    for y in range(len(BLURS)):
        for x in range(len(CANNY)):
            ax.text(x, y, grid[y, x], ha="center", va="center",
                    color="white" if grid[y, x] > 10 else "black")
    ax.set_xticks(range(len(CANNY)), ["%d/%d" % c for c in CANNY])
    ax.set_yticks(range(len(BLURS)), BLURS)
    ax.set(xlabel="Canny low/high", ylabel="블러 커널", title="파라미터 조합별 성공 수(20장 중)")
    fig.colorbar(im)
    save_figure(fig, "param_heatmap.png")

    # 전이: i번 이미지에 가장 좋은 값(IoU 최대)을 j번 이미지에 그대로 쓴다
    solvable = np.flatnonzero(ok.any(axis=0))
    picks = [int(np.where(ok[:, j], iou[:, j], -1).argmax()) for j in solvable]
    transfer = np.array([ok[p][solvable] for p in picks])
    n = len(solvable)
    off = transfer[~np.eye(n, dtype=bool)].mean()
    print("전이 성공률(자기 자신 제외): %.0f%%" % (100 * off))
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(transfer, cmap="Blues", vmin=0, vmax=1.4)
    for y in range(n):
        for x in range(n):
            ax.text(x, y, "O" if transfer[y, x] else "·", ha="center", va="center")
    names = [data[j]["id"] for j in solvable]
    ax.set_xticks(range(n), names)
    ax.set_yticks(range(n), ["%s (%s)" % (m, "/".join(map(str, combos[p])))
                             for m, p in zip(names, picks)])
    ax.set(xlabel="적용한 이미지 B", ylabel="파라미터를 맞춘 이미지 A",
           title="A의 최적 파라미터를 B에 쓰면 성공할까?")
    save_figure(fig, "param_transfer.png")

    # 규칙을 하나씩 추가
    ladder = [("R1 Canny + 최대 사각형", dict(use_close=False, use_hull=False)),
              ("R2 + 닫힘 연산", dict(use_hull=False)),
              ("R3 + 볼록 껍질 (기본값)", {}),
              ("R4 + 화면 테두리 닫기", dict(use_frame=True)),
              ("R5 + 변 연장선 교점", dict(use_frame=True, use_lines=True)),
              ("R6 + 12개 파라미터 + 밝기 점수 (auto)", None)]
    rows, previous = [], set()
    for name, options in ladder:
        hits = set()
        for row in data:
            det = detect_auto(row["image"]) if options is None else \
                detect_fixed(row["image"], Params(**options))
            if judge(det.quad, row["truth"])[0] == "성공":
                hits.add(row["id"])
        rows.append([name, len(hits), " ".join(sorted(hits - previous)) or "-",
                     " ".join(sorted(previous - hits)) or "-"])
        previous = hits
        print(*rows[-1], sep="\t")
    write_csv("rule_ladder.csv", ["규칙", "성공(20장)", "새로 성공", "새로 실패"], rows)


if __name__ == "__main__":
    main()
