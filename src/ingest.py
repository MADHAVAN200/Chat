# src/ingest.py

import re
from PyPDF2 import PdfReader

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract full text from the given PDF file.
    
    Args:
        pdf_path (str): Path to the PDF file.
    
    Returns:
        str: Extracted raw text from PDF.
    """
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def clean_text(text: str) -> str:
    """
    Clean the extracted text by removing extra whitespace and unwanted characters.
    
    Args:
        text (str): Raw extracted text.
    
    Returns:
        str: Cleaned text.
    """
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

def chunk_text(text: str, chunk_size: int = 500) -> list:
    """
    Split text into chunks of approximately chunk_size words for embedding or retrieval.
    
    Args:
        text (str): Cleaned full text.
        chunk_size (int): Desired max number of words per chunk.
    
    Returns:
        List[str]: List of text chunks.
    """
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

# Example test run for module standalone execution
if __name__ == "__main__":
    sample_pdf = "sample.pdf"  # Path to sample PDF file
    raw_text = extract_text_from_pdf(sample_pdf)
    print(f"Extracted text length: {len(raw_text)} characters")
    
    cleaned = clean_text(raw_text)
    print(f"Cleaned text length: {len(cleaned)} characters")
    
    chunks = chunk_text(cleaned, chunk_size=200)
    print(f"Created {len(chunks)} chunks")
    print(f"Sample chunk:\n{chunks[0]}")
