
from pathlib import Path
from PIL import Image, ImageDraw
import argparse
import json
import math
import pymupdf

ROOT = Path(__file__).resolve().parents[1]

PDF_DIR = ROOT / "data/raw/pdfs"
IMAGE_DIR = ROOT / "data/processed/images"
BBOX_DIR = ROOT / "data/processed/bboxes"
OUTPUT_DIR = ROOT / "outputs/preprocessing"

DPI = 200
SCALE = DPI / 72

COLORS = {
    "text": (37, 99, 235),
    "vector": (234, 88, 12),
    "image": (22, 163, 74),
}

# PDF 좌표를 이미지 좌표로 변환
def to_pixel_bbox(bbox, page, pix, padding=0):

    rect = pymupdf.Rect(bbox)

    if not all(math.isfinite(v) for v in rect):
        return None

    rect = pymupdf.Rect(
        rect.x0 - padding,
        rect.y0 - padding,
        rect.x1 + padding,
        rect.y1 + padding
    )

    # 회전된 PDF 페이지도 처리
    rect = rect * page.rotation_matrix

    x0 = max(0, math.floor(rect.x0 * SCALE - pix.x))
    y0 = max(0, math.floor(rect.y0 * SCALE - pix.y))
    x1 = min(pix.width, math.ceil(rect.x1 * SCALE - pix.x))
    y1 = min(pix.height, math.ceil(rect.y1 * SCALE - pix.y))

    if x1 <= x0 or y1 <= y0:
        return None

    return [x0, y0, x1, y1]


def process_page(page, pdf_name):

    for folder in (IMAGE_DIR, BBOX_DIR, OUTPUT_DIR):
        folder.mkdir(parents=True, exist_ok=True)
    page_id = f"{pdf_name}_p{page.number + 1:03d}"

    # 1. 페이지 이미지 렌더링
    pix = page.get_pixmap(
        dpi=DPI,
        colorspace=pymupdf.csRGB,
        alpha=False,
        annots=False
    )

    image_path = IMAGE_DIR / f"{page_id}.png"
    image_path.write_bytes(pix.tobytes("png"))

    image = Image.frombytes(
        "RGB",
        (pix.width, pix.height),
        pix.samples
    )

    objects = []

    # 객체 정보 저장 함수
    def add_object(object_type, bbox, padding=0, **extra):

        pixel_bbox = to_pixel_bbox(
            bbox, page, pix, padding
        )

        if pixel_bbox is None:
            return

        objects.append({
            "id": len(objects),
            "type": object_type,
            "bbox_pdf": list(bbox),
            "bbox_px": pixel_bbox,
            **extra
        })

    # 2. 텍스트 객체 추출
    for word in page.get_text("words"):

        add_object(
            "text",
            word[:4],
            text=word[4],
            block_id=word[5],
            line_id=word[6],
            word_id=word[7]
        )

    # 3. 벡터 객체 추출
    for drawing in page.get_drawings():

        rect = drawing.get("rect")

        if rect is None:
            continue

        stroke_width = drawing.get("width") or 0

        add_object(
            "vector",
            rect,
            padding=max(stroke_width / 2, 0.25),
            path_type=drawing.get("type"),
            stroke_width=stroke_width,
            item_count=len(drawing.get("items", []))
        )

    # 4. 삽입 이미지 객체 추출
    for info in page.get_image_info():

        add_object(
            "image",
            info["bbox"],
            source_width=info["width"],
            source_height=info["height"]
        )

    # 5. JSON 저장
    result = {
        "page_id": page_id,
        "source_pdf": pdf_name + ".pdf",
        "page_number": page.number + 1,
        "dpi": DPI,
        "rotation": page.rotation,
        "width": pix.width,
        "height": pix.height,
        "objects": objects
    }

    json_path = BBOX_DIR / f"{page_id}.json"

    json_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # 6. Bounding Box 시각화
    for view in ["all", "text", "vector", "image"]:

        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)

        for obj in objects:

            if view != "all" and obj["type"] != view:
                continue

            x0, y0, x1, y1 = obj["bbox_px"]

            draw.rectangle(
                [x0, y0, x1 - 1, y1 - 1],
                outline=COLORS[obj["type"]],
                width=2
            )

        overlay.save(
            OUTPUT_DIR / f"{page_id}_{view}.png"
        )

    # 7. 추출 결과 출력
    print(f"\nPAGE: {page_id}")
    print(f"Resolution: {pix.width} x {pix.height}")

    for object_type in COLORS:
        count = sum(
            obj["type"] == object_type
            for obj in objects
        )
        print(f"{object_type}: {count}")


# 실행
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pdf",
        required=True,
        help="PDF filename in data/raw/pdfs"
    )

    parser.add_argument(
        "--pages",
        nargs="+",
        type=int,
        default=[1, 2]
    )

    args = parser.parse_args()

    pdf_path = PDF_DIR / args.pdf

    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    with pymupdf.open(pdf_path) as doc:

        # Check the entire request before writing the first output file.
        invalid = [n for n in args.pages if not 1 <= n <= len(doc)]
        if invalid:
            parser.error(f"Invalid pages {invalid}. Valid range is 1 to {len(doc)}")
        for number in args.pages:
            process_page(doc[number - 1], pdf_path.stem)

    print("\nPDF extraction completed.")
