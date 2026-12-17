"""Member 1: bounded augmentation policy and deterministic visual verification."""
from __future__ import annotations
from pathlib import Path
from typing import Any, Iterable

def build_augmentation(config: dict, seed: int) -> Any:
    """Validated explicit kwargs; unspecified library augmentations are disabled."""
    import math
    allowed={'fliplr','flipud','degrees','mosaic','mixup','hsv_h','hsv_s','hsv_v','translate','scale','shear','perspective','copy_paste','bgr','erasing','cutmix'}
    if type(seed) is not int or set(config)-allowed:raise ValueError('integer seed and supported augmentations required')
    result={k:0.0 for k in allowed};result.update(config)
    if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or not 0<=v<=1 for v in result.values()):raise ValueError('augmentation values must be finite fractions')
    if result['flipud'] or result['degrees']:raise ValueError('vertical flip and rotation excluded')
    return result


def preview_augmentation(image, labels, seed=42):
    """Illustrate horizontal flip only, not a replay of the full stochastic pipeline."""
    import numpy as np
    labels=np.asarray(labels,dtype=float).reshape(-1,5).copy()
    labels[:,1]=1-labels[:,1]
    return np.ascontiguousarray(image[:,::-1]),labels
