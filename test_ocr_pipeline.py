
from pdf_loader import load_pdf_pages
from chunker import chunk_pages

pdf_path = r"C:\Users\ayush\OneDrive\Documents\BENNETT ID CARD.pdf"

print("\nTesting OCR-to-chunking pipeline...\n")

pages = load_pdf_pages(pdf_path)

print(f"Pages extracted: {len(pages)}")

chunks = chunk_pages(pages)

print(f"Chunks created: {len(chunks)}")

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i}")
    print(f"Page: {chunk['page']}")
    print(f"Text available: {bool(chunk['text'].strip())}")

print("\nOCR-to-chunking integration test completed.")
