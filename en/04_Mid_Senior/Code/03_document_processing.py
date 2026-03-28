"""
Document Processing for RAG
==============================
Loading, chunking, and preparing documents for embedding.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

# ============================================================================
# 1. DOCUMENT DATA MODEL
# ============================================================================


@dataclass
class Document:
    """A chunk of text with metadata."""
    text: str
    metadata: dict = field(default_factory=dict)
    doc_id: Optional[str] = None

    @property
    def token_estimate(self) -> int:
        """Rough token count (~4 chars per token for English)."""
        return len(self.text) // 4


# ============================================================================
# 2. DOCUMENT LOADERS
# ============================================================================


class TextFileLoader:
    """Load plain text files."""

    def load(self, file_path: str) -> list[Document]:
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        return [Document(
            text=text,
            metadata={"source": file_path, "type": "text"},
        )]


class MarkdownLoader:
    """Load markdown files, preserving section structure."""

    def load(self, file_path: str) -> list[Document]:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Split by headers
        sections = re.split(r'\n(#{1,3}\s+.+)\n', content)
        documents = []
        current_header = "Introduction"

        for i, section in enumerate(sections):
            if re.match(r'^#{1,3}\s+', section):
                current_header = section.strip().lstrip('#').strip()
            elif section.strip():
                documents.append(Document(
                    text=section.strip(),
                    metadata={
                        "source": file_path,
                        "section": current_header,
                        "type": "markdown",
                    }
                ))

        return documents if documents else [Document(
            text=content, metadata={"source": file_path, "type": "markdown"}
        )]


# ============================================================================
# 3. CHUNKING STRATEGIES
# ============================================================================


class FixedSizeChunker:
    """Split text into fixed-size chunks with overlap.
    Simplest strategy — good baseline.
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = chunk_overlap

    def chunk(self, document: Document) -> list[Document]:
        text = document.text
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]

            if chunk_text.strip():
                chunks.append(Document(
                    text=chunk_text.strip(),
                    metadata={
                        **document.metadata,
                        "chunk_index": len(chunks),
                        "chunk_start": start,
                    }
                ))

            start += self.chunk_size - self.overlap

        return chunks


class RecursiveChunker:
    """Split by natural boundaries: paragraphs → sentences → words.
    Preferred for most RAG applications.
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", " "]

    def chunk(self, document: Document) -> list[Document]:
        return self._split_text(document.text, document.metadata, self.separators)

    def _split_text(self, text: str, metadata: dict,
                    separators: list[str]) -> list[Document]:
        if len(text) <= self.chunk_size:
            return [Document(text=text.strip(), metadata=metadata)] if text.strip() else []

        # Try each separator in order
        for sep in separators:
            if sep in text:
                parts = text.split(sep)
                chunks = []
                current_chunk = ""

                for part in parts:
                    candidate = current_chunk + sep + part if current_chunk else part

                    if len(candidate) <= self.chunk_size:
                        current_chunk = candidate
                    else:
                        if current_chunk.strip():
                            chunks.append(Document(
                                text=current_chunk.strip(),
                                metadata={**metadata, "chunk_index": len(chunks)}
                            ))
                        current_chunk = part

                if current_chunk.strip():
                    chunks.append(Document(
                        text=current_chunk.strip(),
                        metadata={**metadata, "chunk_index": len(chunks)}
                    ))

                return chunks

        # Fallback: character split
        chunker = FixedSizeChunker(self.chunk_size, self.overlap)
        return chunker.chunk(Document(text=text, metadata=metadata))


class SemanticChunker:
    """Split at semantic boundaries using embedding similarity.
    Best quality but slower — use for important documents.
    """

    def __init__(self, embedder, threshold: float = 0.5, min_chunk_size: int = 100):
        self.embedder = embedder
        self.threshold = threshold
        self.min_chunk_size = min_chunk_size

    def chunk(self, document: Document) -> list[Document]:
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', document.text)
        if len(sentences) <= 1:
            return [document]

        # Embed all sentences
        embeddings = self.embedder.embed(sentences)

        # Find breakpoints where consecutive sentences are dissimilar
        chunks = []
        current_chunk_sentences = [sentences[0]]

        for i in range(1, len(sentences)):
            similarity = float(np.dot(embeddings[i], embeddings[i - 1]))

            if similarity < self.threshold and len(" ".join(current_chunk_sentences)) >= self.min_chunk_size:
                chunks.append(Document(
                    text=" ".join(current_chunk_sentences),
                    metadata={**document.metadata, "chunk_index": len(chunks)}
                ))
                current_chunk_sentences = [sentences[i]]
            else:
                current_chunk_sentences.append(sentences[i])

        if current_chunk_sentences:
            chunks.append(Document(
                text=" ".join(current_chunk_sentences),
                metadata={**document.metadata, "chunk_index": len(chunks)}
            ))

        return chunks


# ============================================================================
# 4. DOCUMENT PROCESSING PIPELINE
# ============================================================================


class DocumentProcessor:
    """Full pipeline: load → clean → chunk → prepare for embedding."""

    def __init__(self, chunker=None, min_chunk_length: int = 50):
        self.chunker = chunker or RecursiveChunker()
        self.min_chunk_length = min_chunk_length

    def process(self, documents: list[Document]) -> list[Document]:
        """Process raw documents into chunks ready for embedding."""
        all_chunks = []

        for doc in documents:
            # Clean text
            cleaned_text = self._clean(doc.text)
            doc.text = cleaned_text

            # Chunk
            chunks = self.chunker.chunk(doc)

            # Filter out tiny chunks
            chunks = [c for c in chunks if len(c.text) >= self.min_chunk_length]

            all_chunks.extend(chunks)

        # Assign IDs
        for i, chunk in enumerate(all_chunks):
            chunk.doc_id = f"chunk_{i:05d}"

        return all_chunks

    def _clean(self, text: str) -> str:
        """Clean text for embedding."""
        text = re.sub(r'\s+', ' ', text)           # Normalize whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)     # Max 2 newlines
        text = text.strip()
        return text


# ============================================================================
# 5. DEMO
# ============================================================================


def demo_chunking():
    """Demonstrate different chunking strategies."""
    print("=" * 60)
    print("DOCUMENT CHUNKING DEMO")
    print("=" * 60)

    sample_text = """
Machine Learning Fundamentals

Machine learning is a subset of artificial intelligence that enables systems to learn
and improve from experience without being explicitly programmed. It focuses on the
development of computer programs that can access data and use it to learn for themselves.

The process of learning begins with observations or data, such as examples, direct
experience, or instruction. The goal is to allow computers to learn automatically
without human intervention or assistance and adjust actions accordingly.

Types of Machine Learning

Supervised learning is where you have input variables and an output variable and you
use an algorithm to learn the mapping function from the input to the output. The goal
is to approximate the mapping function so well that when you have new input data, you
can predict the output variables for that data.

Unsupervised learning is where you only have input data and no corresponding output
variables. The goal is to model the underlying structure or distribution in the data
in order to learn more about the data. These are called unsupervised learning because
there is no correct answers and there is no teacher.

Reinforcement learning is about taking suitable action to maximize reward in a
particular situation. It is employed by various software and machines to find the
best possible behavior or path it should take in a specific situation.
"""

    doc = Document(text=sample_text, metadata={"source": "demo"})

    # Fixed-size chunking
    print("\n--- Fixed-Size Chunks (size=200, overlap=30) ---")
    fixed_chunker = FixedSizeChunker(chunk_size=200, chunk_overlap=30)
    fixed_chunks = fixed_chunker.chunk(doc)
    for i, chunk in enumerate(fixed_chunks):
        print(f"\n  Chunk {i} ({len(chunk.text)} chars):")
        print(f"  {chunk.text[:80]}...")

    # Recursive chunking
    print("\n\n--- Recursive Chunks (size=300, overlap=30) ---")
    recursive_chunker = RecursiveChunker(chunk_size=300, chunk_overlap=30)
    recursive_chunks = recursive_chunker.chunk(doc)
    for i, chunk in enumerate(recursive_chunks):
        print(f"\n  Chunk {i} ({len(chunk.text)} chars):")
        print(f"  {chunk.text[:80]}...")

    print(f"\n\nFixed chunks: {len(fixed_chunks)}, Recursive chunks: {len(recursive_chunks)}")


if __name__ == "__main__":
    import numpy as np  # noqa: F811
    demo_chunking()


# ---
# Written by Mohamed Ali (AbuAli)
