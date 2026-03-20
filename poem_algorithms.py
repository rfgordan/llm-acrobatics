import numpy as np
from embedding_tools import Embeddings, UMAPEmbeddings


def nearest_walk(embeddings, start, sequence, lines):
    """Generate a poem by walking through nearest neighbors.

    At each step, picks the nth nearest neighbor (as specified by the sequence).
    The last word of each line becomes the starting word of the next line.

    Args:
        embeddings: An Embeddings or UMAPEmbeddings instance.
        start: The starting word.
        sequence: List of ints — which neighbor to pick at each step (0-indexed).
        lines: Number of lines to generate.

    Returns:
        List of lines, where each line is a list of words.
    """
    poem = []
    word = start
    for _ in range(lines):
        line = [word]
        for n in sequence:
            neighbors = embeddings.nearest(embeddings.vec(word), n=n + 1, exclude=line)
            if not neighbors:
                break
            word = neighbors[-1][0]
            line.append(word)
        poem.append(line)
    return poem


def word_grid(embeddings, top_left, top_right, bottom_left, bottom_right, n,
              exclude=None, keep_corners=False):
    """Generate an nxn grid of words by bilinear interpolation across four corners.

    Args:
        embeddings: An Embeddings or UMAPEmbeddings instance.
        top_left, top_right, bottom_left, bottom_right: Corner words.
        n: Grid size (n x n).
        exclude: Optional list of words to exclude from results.
        keep_corners: If True, the exclude list is not applied at corner positions.

    Returns:
        n x n list of (word, score) tuples.
    """
    tl = embeddings.vec(top_left)
    tr = embeddings.vec(top_right)
    bl = embeddings.vec(bottom_left)
    br = embeddings.vec(bottom_right)

    exclude = set(exclude or [])
    rows = np.linspace(0, 1, n)
    cols = np.linspace(0, 1, n)
    grid = []
    for ri, row in enumerate(rows):
        line = []
        for ci, col in enumerate(cols):
            v = ((1 - col) * (1 - row) * tl + col * (1 - row) * tr
                 + (1 - col) * row * bl + col * row * br)
            is_corner = (ri in (0, n - 1)) and (ci in (0, n - 1))
            ex = set() if (keep_corners and is_corner) else exclude
            word, score = embeddings.nearest(v, n=1, exclude=ex)[0]
            line.append((word, score))
        grid.append(line)
    return grid


def print_grid(grid):
    """Print a word grid, aligned in columns."""
    words = [[w for w, _ in row] for row in grid]
    col_widths = [max(len(row[c]) for row in words) for c in range(len(words[0]))]
    for row in words:
        print("  ".join(w.ljust(col_widths[i]) for i, w in enumerate(row)))


def print_poem(poem):
    """Print a poem (list of lines, each a list of words)."""
    for line in poem:
        print(" ".join(line))
