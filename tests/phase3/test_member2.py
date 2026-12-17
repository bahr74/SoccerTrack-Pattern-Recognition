"""Architecture scaffold checks ONLY. Replace with actual assigned scientific tests during implementation."""
import importlib
from pathlib import Path
import pytest

def test_detect_sequence_pending():
    module=importlib.import_module('soccertrack.phase3.detector')
    with pytest.raises(NotImplementedError):
        module.detect_sequence([],{},{},Path("not-created"))

def test_fuse_detections_pending():
    module=importlib.import_module('soccertrack.phase3.ensemble')
    with pytest.raises(NotImplementedError):
        module.fuse_detections([],{})

