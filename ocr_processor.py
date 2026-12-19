
import pytesseract
from pdf2image import convert_from_path


# Tesseract executable path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_text_from_image(image):
    """Extract text from a single image using OCR."""

    text = pytesseract.image_to_string(image)

    return text.strip()


def extract_text_from_scanned_pdf(pdf_path, page_numbers=None):
    """Extract text from selected scanned PDF pages using OCR."""

    if page_numbers is None:
        images = convert_from_path(pdf_path)
        page_numbers = range(1, len(images) + 1)

    else:
        images = []

        for page_number in page_numbers:

            image = convert_from_path(
                pdf_path,
                first_page=page_number,
                last_page=page_number
            )[0]

            images.append(image)

    pages = []

    for page_number, image in zip(page_numbers, images):

        text = extract_text_from_image(image)

        pages.append({
            "page": page_number,
            "text": text
        })

    return pages
