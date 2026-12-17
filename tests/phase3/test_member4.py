"""Architecture scaffold checks ONLY. Replace with actual assigned scientific tests during implementation."""
import importlib
from pathlib import Path
import pytest

def test_explain_detection_pending():
    module=importlib.import_module('soccertrack.phase3.explainability')
    with pytest.raises(NotImplementedError):
        module.explain_detection(None,{},{},{})

def test_analyse_errors_pending():
    module=importlib.import_module('soccertrack.phase3.error_analysis')
    with pytest.raises(NotImplementedError):
        module.analyse_errors(None,None,{},{})

def test_evaluate_run_pending():
    module=importlib.import_module('soccertrack.phase3.evaluation')
    with pytest.raises(NotImplementedError):
        module.evaluate_run({},{},Path("not-created"))

