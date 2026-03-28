"""
Exercise 02: Document Chunking Strategies
============================================
"""


def exercise_1_fixed_chunking(text: str, chunk_size: int = 200,
                               overlap: int = 30) -> list[str]:
    """Implement fixed-size chunking with overlap.

    Args:
        text: Input text
        chunk_size: Characters per chunk
        overlap: Characters overlap between chunks

    Returns:
        List of chunk strings
    """
    # YOUR CODE HERE
    pass


def exercise_2_sentence_chunking(text: str, max_chunk_size: int = 300) -> list[str]:
    """Chunk text by sentences, grouping sentences until max_chunk_size.
    Split on '. ' (period + space).
    Each chunk should contain complete sentences only.

    Returns:
        List of chunk strings (each containing full sentences)
    """
    # YOUR CODE HERE
    pass


def exercise_3_paragraph_chunking(text: str, max_chunk_size: int = 500) -> list[str]:
    """Chunk text by paragraphs (split on double newline).
    Group consecutive paragraphs until max_chunk_size.
    Never split a paragraph across chunks.

    Returns:
        List of chunk strings
    """
    # YOUR CODE HERE
    pass


def exercise_4_add_metadata(chunks: list[str], source: str) -> list[dict]:
    """Add metadata to each chunk.

    Returns:
        List of {"text": str, "metadata": {"source": str, "chunk_index": int, "char_count": int}}
    """
    # YOUR CODE HERE
    pass


# ============================================================================
# TESTS
# ============================================================================

if __name__ == "__main__":
    passed = 0
    total = 4

    sample_text = "A" * 500

    # Test 1
    try:
        chunks = exercise_1_fixed_chunking(sample_text, chunk_size=200, overlap=30)
        assert chunks is not None
        assert len(chunks) >= 3
        assert len(chunks[0]) == 200
        print(f"✓ Exercise 1 passed ({len(chunks)} chunks)")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 1 failed: {e}")

    # Test 2
    try:
        text = "First sentence here. Second sentence here. Third sentence. Fourth one. Fifth sentence is longer than the others."
        chunks = exercise_2_sentence_chunking(text, max_chunk_size=60)
        assert chunks is not None
        assert all(c.strip().endswith(".") for c in chunks), "Chunks should end with complete sentences"
        print(f"✓ Exercise 2 passed ({len(chunks)} chunks)")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 2 failed: {e}")

    # Test 3
    try:
        text = "Para one.\n\nPara two is a bit longer.\n\nPara three.\n\nPara four is also here."
        chunks = exercise_3_paragraph_chunking(text, max_chunk_size=60)
        assert chunks is not None
        assert len(chunks) >= 2
        print(f"✓ Exercise 3 passed ({len(chunks)} chunks)")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 3 failed: {e}")

    # Test 4
    try:
        result = exercise_4_add_metadata(["chunk1", "chunk2"], source="test.pdf")
        assert result is not None
        assert result[0]["metadata"]["source"] == "test.pdf"
        assert result[0]["metadata"]["chunk_index"] == 0
        assert result[1]["metadata"]["chunk_index"] == 1
        print("✓ Exercise 4 passed")
        passed += 1
    except Exception as e:
        print(f"✗ Exercise 4 failed: {e}")

    print(f"\nResults: {passed}/{total} passed")


# ---
# Written by Mohamed Ali (AbuAli)
