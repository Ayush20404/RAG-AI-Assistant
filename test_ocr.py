
from pdf_loader import load_pdf_pages


pdf_path = r"C:\Users\ayush\OneDrive\Documents\BENNETT ID CARD.pdf"

print("\nTesting scanned PDF OCR...\n")

pages = load_pdf_pages(pdf_path)

print(f"Total pages processed: {len(pages)}")

for page in pages:
    print(f"\nPage: {page['page']}")
    print(f"Text extracted: {bool(page['text'].strip())}")
    print(f"Characters extracted: {len(page['text'])}")

print("\nOCR test completed.")
