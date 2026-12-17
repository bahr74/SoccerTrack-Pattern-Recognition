"""Architecture scaffold checks ONLY. Replace with actual assigned scientific tests during implementation."""
import importlib
from pathlib import Path
import pytest

def test_track_sequence_pending():
    module=importlib.import_module('soccertrack.phase3.tracking')
    with pytest.raises(NotImplementedError):
        module.track_sequence(None,[0,1,2],{})

def test_recover_identity_pending():
    module=importlib.import_module('soccertrack.phase3.reid')
    with pytest.raises(NotImplementedError):
        module.recover_identity(None,None,{})

