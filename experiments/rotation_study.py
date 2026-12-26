"""회전 보강 실험.

표준 테스트셋에는 문서 자체가 45도 이상 돌아간 사진이 없다. 네 모서리가 모두
보이는 사진을 0~90도로 인위적으로 돌려 검출과 좌표 정렬의 한계를 따로 확인한다.
"""
import cv2
import numpy as np

from common import judge, load_dataset, plt, save_figure, write_csv
from scanner.geometry import order_points
from scanner.pipeline import detect_auto, detect_fixed

IDS = ("05", "06", "08", "11", "12", "19")
ANGLES = (0, 15, 30, 40, 45, 50, 60, 75, 90)


def rotate(image, quad, degrees):
    """잘리는 부분이 없도록 캔버스를 키워 돌린다. 빈 곳은 배경 중앙값으로 채운다."""
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -degrees, 1.0)   # 화면상 시계 방향
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    m[:, 2] += (nw / 2 - w / 2, nh / 2 - h / 2)
    edge = np.vstack([image[0], image[-1], image[:, 0], image[:, -1]])
    fill = tuple(float(v) for v in np.median(edge, axis=0))
    out = cv2.warpAffine(image, m, (nw, nh), flags=cv2.INTER_AREA, borderValue=fill)
    return out, (quad @ m[:, :2].T + m[:, 2]).astype(np.float32)


def sum_diff_order(p):
    """비교용: 널리 쓰이는 x+y / x-y 정렬."""
    s, d = p.sum(axis=1), p[:, 0] - p[:, 1]
    return p[[s.argmin(), d.argmax(), s.argmax(), d.argmin()]]


def main():
    data = [r for r in load_dataset() if r["id"] in IDS]
    rows = []
    for angle in ANGLES:
        n = dict(fixed=0, auto=0, mine=0, naive=0)
        for row in data:
            image, truth = rotate(row["image"], row["truth"], angle)
            n["fixed"] += judge(detect_fixed(image).quad, truth)[0] == "성공"
            n["auto"] += judge(detect_auto(image).quad, truth)[0] == "성공"
            shuffled = truth[[2, 0, 3, 1]]
            n["mine"] += np.allclose(order_points(shuffled), truth)
            n["naive"] += np.allclose(sum_diff_order(shuffled), truth)
        rows.append([angle] + [int(n[k]) for k in ("fixed", "auto", "mine", "naive")])
        print(*rows[-1], sep="\t")
    write_csv("rotation.csv", ["회전각", "검출 fixed(6장)", "검출 auto(6장)",
                               "방향 정확: 직접 구현", "방향 정확: x+y/x-y"], rows)
    arr = np.array(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, cols, title in ((axes[0], ((1, "fixed"), (2, "auto")), "사각형 검출 성공"),
                            (axes[1], ((3, "직접 구현(각도 정렬)"), (4, "x+y / x-y 정렬")),
                             "글자 방향까지 맞는 정렬")):
        for (col, label), color, style in zip(cols, ("#2a78d6", "#eb6834"), ("o-", "s--")):
            ax.plot(arr[:, 0], arr[:, col], style, color=color, label=label, lw=2)
        ax.axvline(45, color="gray", lw=1, ls=":")
        ax.set(title=title, xlabel="회전각(도)", ylabel="6장 중", ylim=(-0.3, 6.5))
        ax.legend(frameon=False)
    save_figure(fig, "rotation.png")


if __name__ == "__main__":
    main()
