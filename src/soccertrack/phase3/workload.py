"""Member 5 facade: Phase 3 external-workload indicators are implemented in place in ``soccertrack.workload``.

External-load estimates only; never physiological fatigue, injury-risk or clinical measures.
"""
from soccertrack.workload import (
    DEFAULTS, extended_summary, kinematics, match_tracks_to_gt, occupancy_grid, pair_tracks, perturb_tracks,
    player_view_tracks, savgol_1d, savgol_coefficients, segment_tracks, window_distance,
    smooth_positions, summarise, workload_pipeline,
)

__all__ = [
    'smooth_positions', 'kinematics', 'summarise', 'segment_tracks', 'extended_summary', 'occupancy_grid',
    'match_tracks_to_gt', 'player_view_tracks', 'pair_tracks', 'window_distance', 'perturb_tracks',
    'workload_pipeline', 'savgol_1d', 'savgol_coefficients', 'DEFAULTS',
]
