CHUNK_WORDS = 250  # about 330 tokens, inside bge-small's 512-token limit
OVERLAP_WORDS = 40


def chunk_text(text):
    # Split on words, so every chunk is a similar size. Neighbouring chunks share
    # OVERLAP_WORDS so a sentence cut at a boundary still appears whole in one of them.
    words = text.split()
    if not words:
        return []
    step = CHUNK_WORDS - OVERLAP_WORDS
    chunks = []
    # Looping by the overlapping steps.
    for start in range(0, len(words), step):
        # 0-249, 210-459... 
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks


if __name__ == "__main__":
    sample = " ".join(f"w{i}" for i in range(600))
    for i, c in enumerate(chunk_text(sample)):
        words = c.split()
        print(i, len(words), words[0], words[-1])
