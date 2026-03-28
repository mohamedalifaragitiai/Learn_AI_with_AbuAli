"""
Solutions for Exercise 02: Document Chunking Strategies
"""


def exercise_1_fixed_chunking(text, chunk_size=200, overlap=30):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def exercise_2_sentence_chunking(text, max_chunk_size=300):
    sentences = [s.strip() + "." for s in text.split(". ") if s.strip()]
    # Fix double period
    sentences = [s.rstrip(".") + "." for s in sentences]

    chunks = []
    current = ""
    for sent in sentences:
        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= max_chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sent

    if current:
        chunks.append(current)
    return chunks


def exercise_3_paragraph_chunking(text, max_chunk_size=500):
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""

    for para in paragraphs:
        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)
    return chunks


def exercise_4_add_metadata(chunks, source):
    return [
        {
            "text": chunk,
            "metadata": {
                "source": source,
                "chunk_index": i,
                "char_count": len(chunk),
            }
        }
        for i, chunk in enumerate(chunks)
    ]


# ---
# Written by Mohamed Ali (AbuAli)
