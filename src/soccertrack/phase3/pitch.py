"""Member 5 facade: Phase 3 pitch mapping is implemented in place in ``soccertrack.pitch``.

Importing this module does not import OpenCV; cv2 is loaded lazily by the functions that need it.
"""
from soccertrack.pitch import (
    KNOWN_KEYPOINT_SWAPS, METHODS, PITCH_LENGTH_M, PITCH_WIDTH_M, PitchMapping, canonical_to_corner,
    corner_to_canonical, fit_fisheye, fit_mapping, foot_points, landmark_errors, leave_one_out_error,
    load_calibration, mapping_regularity, parse_keypoints, project_tracks, to_pitch, undistortion_map_y,
)

__all__ = [
    'load_calibration', 'fit_mapping', 'leave_one_out_error', 'to_pitch', 'project_tracks', 'landmark_errors',
    'mapping_regularity', 'fit_fisheye', 'undistortion_map_y', 'parse_keypoints', 'foot_points',
    'corner_to_canonical', 'canonical_to_corner', 'PitchMapping', 'METHODS', 'PITCH_LENGTH_M', 'PITCH_WIDTH_M',
    'KNOWN_KEYPOINT_SWAPS',
]
