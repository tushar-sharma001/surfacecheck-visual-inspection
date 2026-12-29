import numpy as np


def image_score(heat):
    """Mean of largest 1% of cells; shared verbatim by calibration/evaluation/API."""
    cells = np.asarray(heat).reshape(-1)
    k = max(1, int(np.ceil(cells.size * 0.01)))
    return float(np.partition(cells, -k)[-k:].mean())
