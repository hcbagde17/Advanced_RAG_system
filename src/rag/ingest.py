# ingest.py - Load PDFs and text files, clean text, add metadata.

import os
import re

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document

from src.rag.config import settings


class DataIngestor:

    def __init__(self, data_directory=None):
        self.data_dir = data_directory or settings.DATA_RAW_DIR

    def load_documents(self):
        """Load all PDFs and .txt files from the data directory."""
        docs = []

        # Load PDFs (PyPDFLoader splits by page automatically)
        pdf_loader = DirectoryLoader(self.data_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
        docs.extend(pdf_loader.load())

        # Load plain text files
        txt_loader = DirectoryLoader(self.data_dir, glob="**/*.txt", loader_cls=TextLoader)
        docs.extend(txt_loader.load())

        return self._clean_and_tag(docs)

    def _clean_and_tag(self, docs):
        """Normalize whitespace and attach required metadata to each page."""
        result = []
        for doc in docs:
            source_path = doc.metadata.get("source", "unknown")
            file_name   = os.path.basename(source_path)
            # PyPDFLoader gives 0-indexed pages, convert to 1-indexed
            page_num    = doc.metadata.get("page", 0) + 1
            doc_type    = "pdf" if file_name.lower().endswith(".pdf") else "text"

            clean_text = re.sub(r"\s+", " ", doc.page_content).strip()

            metadata = {
                "source":        file_name,
                "page":          page_num,
                "section":       self._find_section(doc.page_content),
                "year":          self._find_year(doc.page_content),
                "document_type": doc_type,
            }

            result.append(Document(page_content=clean_text, metadata=metadata))

        return result

    def _find_section(self, text):
        """Return the first short title-case line as a section heading, else 'General'."""
        for line in text.split("\n"):
            line = line.strip()
            if 0 < len(line) < 60 and line.istitle():
                return line
        return "General"

    def _find_year(self, text):
        """Find the first 4-digit year (19xx or 20xx) in the text, else 2024."""
        match = re.search(r"\b(19|20)\d{2}\b", text)
        return int(match.group(0)) if match else 2024