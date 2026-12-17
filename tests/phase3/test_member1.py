"""Architecture scaffold checks ONLY. Replace with actual assigned scientific tests during implementation."""
import importlib
from pathlib import Path
import pytest

def test_prepare_dataset_pending():
    module=importlib.import_module('soccertrack.phase3.dataset_yolo')
    with pytest.raises(NotImplementedError):
        module.prepare_dataset({}, {}, Path("not-created"))

def test_build_augmentation_pending():
    module=importlib.import_module('soccertrack.phase3.augmentation')
    with pytest.raises(NotImplementedError):
        module.build_augmentation({},42)

def test_train_model_pending():
    module=importlib.import_module('soccertrack.phase3.training')
    with pytest.raises(NotImplementedError):
        module.train_model({},{},{},Path("not-created"))

