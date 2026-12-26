"""문서 스캐너 실행 파일.

    python main.py 사진.jpg              # 단계별 윈도우 + 트랙바
    python main.py                       # 경로를 물어본다
    python main.py 사진.jpg --no-gui     # 창 없이 단계별 이미지를 파일로 저장
    python main.py --webcam              # 웹캠 보드
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

from scanner.io_utils import read_image, write_image
from scanner.pdf_export import save_pdf
from scanner.pipeline import Params, draw_detection, odd, scan

PANEL = "Trackbar Panel"
WINDOWS = ("1 Original", "2 Preprocessed", "3 Edges", "4 Contours", "5 Result")


def fit(image, width=420, height=480):
    """창에 맞게 비율을 유지하며 축소한다."""
    s = min(width / image.shape[1], height / image.shape[0], 1.0)
    return cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def message_image(text):
    canvas = np.full((480, 420, 3), 50, np.uint8)
    cv2.putText(canvas, text, (30, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return canvas


def save_result(out_dir, stem, warped, binary, pdf):
    saved = [write_image(os.path.join(out_dir, stem + "_scanned.png"), binary),
             write_image(os.path.join(out_dir, stem + "_color.jpg"), warped)]
    if pdf:
        saved.append(save_pdf(os.path.join(out_dir, stem + "_scanned.pdf"), [binary]))
    for path in saved:
        print("저장:", path)


def window_closed(name):
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def run_gui(image, stem, args):
    for i, name in enumerate(WINDOWS):
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(name, 20 + (i % 3) * 440, 40 + (i // 3) * 420)
    cv2.namedWindow(PANEL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PANEL, 460, 220)
    cv2.moveWindow(PANEL, 900, 460)

    def nothing(_):
        pass
    cv2.createTrackbar("Blur Kernel", PANEL, args.blur, 31, nothing)
    cv2.createTrackbar("Canny Low", PANEL, args.low, 500, nothing)
    cv2.createTrackbar("Canny High", PANEL, args.high, 500, nothing)
    cv2.createTrackbar("Auto (0/1)", PANEL, int(args.auto), 1, nothing)
    print("트랙바로 조절하세요. s=저장, p=PDF 저장, q 또는 ESC=종료")

    previous, warped, binary = None, None, None
    while True:
        values = tuple(cv2.getTrackbarPos(n, PANEL) for n in
                       ("Blur Kernel", "Canny Low", "Canny High", "Auto (0/1)"))
        if values != previous and min(values) >= 0:   # 값이 바뀐 때만 다시 계산
            previous = values
            params = Params(blur=odd(values[0]), canny_low=values[1], canny_high=values[2])
            detection, warped, binary = scan(image, params, bool(values[3]), not args.fixed_a4)
            result = message_image("Document not found") if binary is None else binary
            views = (image, detection.blurred, detection.edges,
                     draw_detection(image, detection), result)
            for name, view in zip(WINDOWS, views):
                cv2.imshow(name, fit(view))
            panel = np.full((90, 460, 3), 240, np.uint8)
            text = "AUTO" if values[3] else "blur=%d  low=%d  high=%d" % (
                params.blur, min(values[1:3]), max(values[1:3]))
            cv2.putText(panel, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2)
            cv2.putText(panel, "s: save  p: pdf  q: quit", (15, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 60, 0), 1)
            cv2.imshow(PANEL, panel)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27) or window_closed(PANEL):
            break
        if key in (ord("s"), ord("p")):
            if binary is None:
                print("문서를 찾지 못해 저장하지 않았습니다. 트랙바를 조절해 보세요.")
            else:
                save_result(args.output, stem, warped, binary, args.pdf or key == ord("p"))
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return 0


def run_batch(image, stem, args):
    """GUI가 없는 환경(Colab 등)용: 단계별 이미지를 파일로 남긴다."""
    params = Params(blur=odd(args.blur), canny_low=args.low, canny_high=args.high)
    detection, warped, binary = scan(image, params, args.auto, not args.fixed_a4)
    stages = (("1_original", image), ("2_preprocessed", detection.blurred),
              ("3_edges", detection.edges), ("4_contours", draw_detection(image, detection)))
    for name, view in stages:
        write_image(os.path.join(args.output, "%s_%s.jpg" % (stem, name)), view)
    if binary is None:
        print("문서를 찾지 못했습니다. --auto 또는 --blur/--low/--high를 바꿔 보세요.")
        return 1
    print("꼭짓점(좌상, 우상, 우하, 좌하):", detection.quad.round(1).tolist())
    save_result(args.output, stem, warped, binary, args.pdf)
    return 0


def run_webcam(args, capture=None):
    """웹캠 보드: 실시간 윤곽 표시, s=캡처 후 변환 저장, q=종료."""
    capture = capture or cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print("카메라를 열 수 없습니다. OS의 카메라 권한과 --camera 번호를 확인하세요.")
        return 1
    params = Params(blur=odd(args.blur), canny_low=args.low, canny_high=args.high)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("카메라 프레임을 읽지 못해 종료합니다.")
                return 1
            detection, warped, binary = scan(frame, params, args.auto, not args.fixed_a4)
            view = draw_detection(frame, detection)
            cv2.putText(view, "s: save  q: quit", (15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.imshow("Webcam Scanner", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return 0
            if key == ord("s"):
                if binary is None:
                    print("현재 프레임에서 문서를 찾지 못했습니다.")
                else:
                    stem = time.strftime("webcam_%Y%m%d_%H%M%S")
                    write_image(os.path.join(args.output, stem + "_frame.jpg"), frame)
                    save_result(args.output, stem, warped, binary, args.pdf)
    finally:
        capture.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="OpenCV 문서 스캐너")
    p.add_argument("image", nargs="?", help="이미지 경로(생략하면 물어봅니다)")
    p.add_argument("--blur", type=int, default=7, help="가우시안 커널 크기(기본 7)")
    p.add_argument("--low", type=int, default=50, help="Canny 낮은 임계값(기본 50)")
    p.add_argument("--high", type=int, default=150, help="Canny 높은 임계값(기본 150)")
    p.add_argument("--auto", action="store_true", help="여러 파라미터를 시도해 자동 선택")
    p.add_argument("--no-gui", action="store_true", help="창 없이 파일로만 저장")
    p.add_argument("--pdf", action="store_true", help="저장할 때 PDF도 만든다")
    p.add_argument("--fixed-a4", action="store_true", help="비율 자동 보정을 끄고 A4로 고정")
    p.add_argument("-o", "--output", default="captures", help="저장 폴더(기본 captures)")
    p.add_argument("--webcam", action="store_true", help="웹캠 보드 실행")
    p.add_argument("--camera", type=int, default=0, help="카메라 번호(기본 0)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.webcam:
        return run_webcam(args)
    path = args.image or input("이미지 경로를 입력하세요: ")
    path = os.path.expanduser(path.strip().strip("'\""))
    try:
        image = read_image(path)
    except (OSError, ValueError) as error:
        print("오류:", error)
        return 2
    stem = os.path.splitext(os.path.basename(path))[0]
    return (run_batch if args.no_gui else run_gui)(image, stem, args)


if __name__ == "__main__":
    sys.exit(main())
