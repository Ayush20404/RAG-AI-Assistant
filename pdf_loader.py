
from pypdf import PdfReader
from ocr_processor import extract_text_from_scanned_pdf


def load_pdf_pages(pdf_path):

    try:
        reader = PdfReader(pdf_path)

    except FileNotFoundError:
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = []
    pages_needing_ocr = []

    # First, attempt normal text extraction
    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text() or ""

        pages.append({
            "page": page_number,
            "text": page_text.strip()
        })

        if not page_text.strip():
            pages_needing_ocr.append(page_number)

    # Apply OCR only if some pages have no extractable text
    if pages_needing_ocr:

        print(f"Applying OCR to pages: {pages_needing_ocr}")
    
        ocr_pages = extract_text_from_scanned_pdf(
            pdf_path,
            page_numbers=pages_needing_ocr
        )

        for page_number in pages_needing_ocr:

            ocr_text = ocr_pages[page_number - 1]["text"]

            pages[page_number - 1]["text"] = ocr_text

    return pages


def load_pdf(pdf_path):

    pages = load_pdf_pages(pdf_path)

    text = "\n".join(
        page["text"]
        for page in pages
        if page["text"]
    )

    return text
