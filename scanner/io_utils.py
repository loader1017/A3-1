"""이미지 입출력. 한글/공백 경로에서도 동작하도록 imdecode/imencode를 쓴다."""
import os

import cv2
import numpy as np


def read_image(path):
    """이미지를 (Height, Width, 3) BGR uint8 배열로 읽는다."""
    if not os.path.isfile(path):
        raise FileNotFoundError("이미지 파일을 찾을 수 없습니다: %s" % path)
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("이미지로 해석할 수 없는 파일입니다: %s" % path)
    return image


def write_image(path, image):
    """확장자(jpg/png)에 맞게 인코딩해 저장한다."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    ok, buffer = cv2.imencode(os.path.splitext(path)[1], image)
    if not ok:
        raise ValueError("이미지 인코딩 실패: %s" % path)
    buffer.tofile(path)
    return path
