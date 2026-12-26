"""[보너스 3] 스캔 결과를 PDF로 저장한다(이 파일에서만 Pillow를 쓴다)."""
import os

import cv2


def save_pdf(path, images, dpi=200):
    """그레이스케일/BGR 이미지 목록을 한 장에 한 페이지씩 PDF로 저장한다."""
    from PIL import Image  # PDF를 쓰지 않는 사용자는 Pillow가 없어도 된다

    if not images:
        raise ValueError("PDF로 저장할 이미지가 없습니다.")
    pages = []
    for image in images:
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pages.append(Image.fromarray(image))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    pages[0].save(path, "PDF", resolution=dpi, save_all=True, append_images=pages[1:])
    return path
