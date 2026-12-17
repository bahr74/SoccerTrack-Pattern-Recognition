"""Architecture scaffold checks ONLY. Replace with actual assigned scientific tests during implementation."""
import importlib
from pathlib import Path
import pytest

def test_load_calibration_pending():
    module=importlib.import_module('soccertrack.phase3.pitch')
    with pytest.raises(NotImplementedError):
        module.load_calibration("999003", Path("not-opened"))

def test_fit_mapping_pending():
    module=importlib.import_module('soccertrack.phase3.pitch')
    with pytest.raises(NotImplementedError):
        module.fit_mapping({})

def test_leave_one_out_error_pending():
    module=importlib.import_module('soccertrack.phase3.pitch')
    with pytest.raises(NotImplementedError):
        module.leave_one_out_error({})

def test_to_pitch_pending():
    module=importlib.import_module('soccertrack.phase3.pitch')
    with pytest.raises(NotImplementedError):
        module.to_pitch(None,None,(105.0,68.0))

def test_smooth_positions_pending():
    module=importlib.import_module('soccertrack.phase3.workload')
    with pytest.raises(NotImplementedError):
        module.smooth_positions(None,{})

def test_kinematics_pending():
    module=importlib.import_module('soccertrack.phase3.workload')
    with pytest.raises(NotImplementedError):
        module.kinematics(None,25.0)

def test_summarise_pending():
    module=importlib.import_module('soccertrack.phase3.workload')
    with pytest.raises(NotImplementedError):
        module.summarise(None,"999003","synthetic",{})

