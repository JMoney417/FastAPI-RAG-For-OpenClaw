def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    separators: list[str] | None = None,
) -> list[str]:
    """Split text into overlapping chunks using recursive separators."""
    if not text.strip():
        return []
    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]

    chunks = []
    # Try each separator in priority order
    for sep in separators:
        if sep in text:
            splits = text.split(sep)
            current_chunk = ""
            for split in splits:
                candidate = current_chunk + sep + split if current_chunk else split
                if len(candidate) <= chunk_size:
                    current_chunk = candidate
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = split
            if current_chunk:
                chunks.append(current_chunk.strip())
            break
    else:
        # No separator found — force split by chunk_size
        for i in range(0, len(text), chunk_size - chunk_overlap):
            chunks.append(text[i : i + chunk_size].strip())

    # Apply overlap: prepend tail of previous chunk to next
    if chunk_overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_tail = chunks[i - 1][-chunk_overlap:]
            overlapped.append(prev_tail + " " + chunks[i])
        chunks = overlapped

    return [c for c in chunks if c]
