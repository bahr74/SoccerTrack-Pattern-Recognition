"""Phase 3 (Member 5): image -> pitch mapping in metres from SoccerTrack v2 calibration resources.

Coordinate conventions (verified on the data, never assumed)
-----------------------------------------------------------
* Source calibration (``<match>_keypoints.json``): keys are pitch landmarks ``"(x,y)"`` in metres with the origin
  at a pitch corner, ``x`` in [0, 105] along the length and ``y`` in [0, 68] across the width; values are raw
  (distorted) panorama pixels. For 117093 the ``y=0`` touchline is at the top of the image (far side).
* Canonical PitchTrack (Contracts section 12): centred 105 x 68 m pitch, ``x_m`` in [-52.5, 52.5], ``y_m`` in
  [-34, 34]. Declared diagram: ``x_m`` positive to the right of the camera view, ``y_m`` positive towards the far
  touchline ("up" when the pitch is drawn as the camera sees it). ``load_calibration`` measures which touchline
  is at the top of the image and the conversion follows that measurement.
* Timestamp ``t = frame / fps`` seconds from the clip start. Foot point = bottom-centre of the box.

Camera model
------------
SoccerTrack v2's official calibration fits a single-view OpenCV *fisheye* model to the 65 pitch landmarks
(flags RECOMPUTE_EXTRINSIC | FIX_SKEW | CHECK_COND | FIX_K3 | FIX_K4) and a planar homography between pitch
metres and the undistorted image. The released video is a stitched panorama, so a single camera model is only an
approximation; ``fit_mapping`` therefore offers several declared methods that are compared by leave-one-out
landmark error in ``leave_one_out_error``. No method invents metres: everything is fitted to the official
landmarks and every residual is reported.

OpenCV is imported lazily so ``import soccertrack.phase3.pitch`` stays free of heavy backends.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

METHODS = (
    "matrix",                    # declared 3x3 image->pitch matrix (synthetic tests / external calibration)
    "raw_homography",            # one homography on raw (distorted) pixels: ignores the lens / stitching
    "official_homography",       # fisheye from keypoints + the released <match>_homography.npy (pitch->undistorted)
    "fisheye_homography",        # fisheye + least-squares homography undistorted px -> pitch (all landmarks)
    "fisheye_homography_poly",   # fisheye_homography + ridge-regularised polynomial residual correction
)

_FISHEYE_FLAG_NAMES = ("CALIB_RECOMPUTE_EXTRINSIC", "CALIB_FIX_SKEW", "CALIB_CHECK_COND", "CALIB_FIX_K3",
                       "CALIB_FIX_K4")

# Official annotation defect (SoccerTrack-v2 docs/calibration-findings.md): two transposed labels in 132831.
KNOWN_KEYPOINT_SWAPS = {"132831": [("(88.5,13.84)", "(105,54.16)")]}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_keypoints(path: Path) -> tuple[list[str], "np.ndarray", "np.ndarray"]:
    """Read ``{"(x,y)": [u, v]}`` -> (labels, pitch_corner_m [N,2], image_px [N,2])."""
    import numpy as np

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = list(data)
    pitch = np.array([[float(v) for v in key.strip("()").split(",")] for key in labels], dtype=float)
    image = np.array([data[key] for key in labels], dtype=float)
    if pitch.shape != (len(labels), 2) or image.shape != (len(labels), 2):
        raise ValueError(f"{path}: keypoints must map '(x,y)' labels to [u, v] pixels")
    return labels, pitch, image


def _find(directory: Path, match_id: str, suffix: str) -> Path | None:
    for candidate in (directory / f"{match_id}{suffix}", directory / match_id / f"{match_id}{suffix}",
                      directory / "raw" / match_id / f"{match_id}{suffix}"):
        if candidate.is_file():
            return candidate
    return None


def load_calibration(match_id: str, calibration_dir: Path, image_size: tuple[int, int] | None = None
                     ) -> dict[str, Any]:
    """Load landmarks (+ optional released homography / undistortion map / intrinsics) and verify axes.

    ``calibration_dir`` may hold ``<match>_*`` files directly or in ``<match>/``. Files are opened read-only and
    hashed. ``image_size`` = (width, height) of the frames the landmarks were annotated on; it is required for the
    fisheye fit and should come from the decoded video (it is checked against the landmark extent).
    """
    import numpy as np

    calibration_dir = Path(calibration_dir)
    keypoints_path = _find(calibration_dir, match_id, "_keypoints.json")
    if keypoints_path is None:
        raise FileNotFoundError(f"no {match_id}_keypoints.json under {calibration_dir}: calibration unavailable")
    labels, pitch, image = parse_keypoints(keypoints_path)
    corrections = []
    for a, b in KNOWN_KEYPOINT_SWAPS.get(str(match_id), []):
        if a in labels and b in labels:
            i, j = labels.index(a), labels.index(b)
            image[[i, j]] = image[[j, i]]
            corrections.append(f"swapped image points of {a} and {b} (official data_corrections)")
    if pitch[:, 0].min() < -1e-6 or pitch[:, 0].max() > PITCH_LENGTH_M + 1e-6 or pitch[:, 1].min() < -1e-6 \
            or pitch[:, 1].max() > PITCH_WIDTH_M + 1e-6:
        raise ValueError("landmark labels are not corner-origin 105 x 68 m coordinates")
    # Orientation is measured: which touchline (y=0 or y=68) is higher in the image?
    far0 = image[np.isclose(pitch[:, 1], 0.0), 1]
    far68 = image[np.isclose(pitch[:, 1], PITCH_WIDTH_M), 1]
    if len(far0) < 2 or len(far68) < 2:
        raise ValueError("both touchlines need landmarks to verify orientation")
    y0_at_top = bool(np.median(far0) < np.median(far68))
    left0 = image[np.isclose(pitch[:, 0], 0.0), 0]
    left105 = image[np.isclose(pitch[:, 0], PITCH_LENGTH_M), 0]
    x0_at_left = bool(np.median(left0) < np.median(left105))
    if image_size is not None:
        w, h = image_size
        if image[:, 0].max() > w or image[:, 1].max() > h or image.min() < 0:
            raise ValueError(f"landmarks fall outside the declared {w}x{h} frame")
    files = {"keypoints": keypoints_path}
    for key, suffix in (("homography", "_homography.npy"), ("mapy", "_mapy.npy"), ("mapx", "_mapx.npy"),
                        ("intrinsics", "_camera_intrinsics.npz")):
        found = _find(calibration_dir, match_id, suffix)
        if found is not None:
            files[key] = found
    homography = np.load(files["homography"]) if "homography" in files else None
    return {
        "calibration_id": f"soccertrack_v2_{match_id}_keypoints",
        "match_id": str(match_id),
        "labels": labels,
        "pitch_corner_m": pitch,
        "image_px": image,
        "image_size": tuple(image_size) if image_size else None,
        "homography_pitch_to_undistorted": homography,
        "files": {k: str(v) for k, v in files.items()},
        "sha256": {k: _sha256(v) for k, v in files.items()},
        "orientation": {"y0_touchline_at_image_top": y0_at_top, "x0_goal_at_image_left": x0_at_left},
        "corrections": corrections,
    }


def corner_to_canonical(points: "np.ndarray", orientation: dict[str, bool] | None = None) -> "np.ndarray":
    """Corner-origin metres -> canonical centred metres (x right in camera view, y towards far touchline)."""
    import numpy as np

    orientation = orientation or {"y0_touchline_at_image_top": True, "x0_goal_at_image_left": True}
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    x = p[:, 0] - PITCH_LENGTH_M / 2 if orientation["x0_goal_at_image_left"] else PITCH_LENGTH_M / 2 - p[:, 0]
    y = PITCH_WIDTH_M / 2 - p[:, 1] if orientation["y0_touchline_at_image_top"] else p[:, 1] - PITCH_WIDTH_M / 2
    return np.stack([x, y], axis=1)


def canonical_to_corner(points: "np.ndarray", orientation: dict[str, bool] | None = None) -> "np.ndarray":
    """Inverse of :func:`corner_to_canonical` (it is an involution up to the offsets)."""
    import numpy as np

    orientation = orientation or {"y0_touchline_at_image_top": True, "x0_goal_at_image_left": True}
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    x = p[:, 0] + PITCH_LENGTH_M / 2 if orientation["x0_goal_at_image_left"] else PITCH_LENGTH_M / 2 - p[:, 0]
    y = PITCH_WIDTH_M / 2 - p[:, 1] if orientation["y0_touchline_at_image_top"] else p[:, 1] + PITCH_WIDTH_M / 2
    return np.stack([x, y], axis=1)


def _fisheye_flags():
    import cv2

    flags = 0
    for name in _FISHEYE_FLAG_NAMES:
        flags += getattr(cv2.fisheye, name)
    return flags


def fit_fisheye(pitch_corner_m: "np.ndarray", image_px: "np.ndarray", image_size: tuple[int, int]
                ) -> dict[str, Any]:
    """Official SoccerTrack v2 single-view fisheye fit; raises if CALIB_CHECK_COND rejects the fit."""
    import cv2
    import numpy as np

    w, h = image_size
    objp = np.concatenate([pitch_corner_m, np.zeros((len(pitch_corner_m), 1))], 1).astype(np.float32)
    imgp = np.asarray(image_px, dtype=np.float32).reshape(-1, 1, 2)
    criteria = (cv2.TermCriteria_COUNT + cv2.TermCriteria_EPS, 100, 1e-6)
    rms, K, D, _, _ = cv2.fisheye.calibrate([objp.reshape(-1, 1, 3)], [imgp], (w, h), np.zeros((3, 3)),
                                            np.zeros((4, 1)), None, None, flags=_fisheye_flags(), criteria=criteria)
    Knew = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=1)
    return {"K": K, "D": D, "Knew": Knew, "rms_px": float(rms), "image_size": (int(w), int(h)),
            "flags": list(_FISHEYE_FLAG_NAMES)}


def undistortion_map_y(fisheye: dict[str, Any]) -> "np.ndarray":
    """Rebuild the official ``mapy`` (CV_16SC2 interpolation table) to verify intrinsics byte-for-byte."""
    import cv2
    import numpy as np

    _, mapy = cv2.fisheye.initUndistortRectifyMap(fisheye["K"], fisheye["D"], np.eye(3), fisheye["Knew"],
                                                  fisheye["image_size"], cv2.CV_16SC2)
    return mapy


def _undistort(points: "np.ndarray", fisheye: dict[str, Any]) -> "np.ndarray":
    import cv2
    import numpy as np

    p = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    if len(p) == 0:
        return np.zeros((0, 2))
    return cv2.fisheye.undistortPoints(p, fisheye["K"], fisheye["D"], P=fisheye["Knew"]).reshape(-1, 2)


def _apply_h(H: "np.ndarray", points: "np.ndarray") -> "np.ndarray":
    import numpy as np

    p = np.asarray(points, dtype=float).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, dtype=float).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:3]


def _poly_features(points: "np.ndarray", degree: int, image_size: tuple[int, int]) -> "np.ndarray":
    import numpy as np

    w, h = image_size
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    x, y = (p[:, 0] - w / 2) / (w / 2), (p[:, 1] - h / 2) / (h / 2)
    return np.stack([x ** i * y ** j for i in range(degree + 1) for j in range(degree + 1 - i)], axis=1)


@dataclass
class PitchMapping:
    """Fitted image -> pitch mapping. ``image_to_pitch`` returns canonical centred metres."""

    method: str
    calibration_id: str
    orientation: dict[str, bool]
    image_size: tuple[int, int] | None = None
    matrix: Any = None                 # 'matrix' / 'raw_homography': 3x3 image px -> output frame
    matrix_output: str = "corner"      # frame of `matrix` output: 'corner' or 'canonical'
    fisheye: dict[str, Any] | None = None
    h_undistorted_to_corner: Any = None
    poly_degree: int = 0
    poly_ridge: float = 0.0
    poly_coef: Any = None
    details: dict[str, Any] = field(default_factory=dict)

    def _corner_base(self, image_points: "np.ndarray") -> "np.ndarray":
        if self.method in ("matrix", "raw_homography"):
            return _apply_h(self.matrix, image_points)
        return _apply_h(self.h_undistorted_to_corner, _undistort(image_points, self.fisheye))

    def image_to_pitch(self, image_points: "np.ndarray") -> "np.ndarray":
        """Raw image pixels [N,2] -> canonical metres [N,2] (non-finite where the projection is undefined)."""
        import numpy as np

        p = np.asarray(image_points, dtype=float).reshape(-1, 2)
        if len(p) == 0:
            return np.zeros((0, 2))
        out = self._corner_base(p)
        if self.method == "matrix" and self.matrix_output == "canonical":
            return out
        if self.poly_coef is not None:
            out = out + _poly_features(p, self.poly_degree, self.image_size) @ self.poly_coef
        return corner_to_canonical(out, self.orientation)

    def pitch_to_image(self, pitch_points: "np.ndarray", iterations: int = 20) -> "np.ndarray":
        """Canonical metres -> raw pixels by Gauss-Newton inversion of ``image_to_pitch`` (for overlays)."""
        import numpy as np

        target = np.asarray(pitch_points, dtype=float).reshape(-1, 2)
        if len(target) == 0:
            return np.zeros((0, 2))
        # initial guess from the base (polynomial-free) model
        if self.method in ("matrix", "raw_homography"):
            corner = target if (self.method == "matrix" and self.matrix_output == "canonical") \
                else canonical_to_corner(target, self.orientation)
            guess = _apply_h(np.linalg.inv(self.matrix), corner)
        else:
            import cv2

            und = _apply_h(np.linalg.inv(self.h_undistorted_to_corner), canonical_to_corner(target, self.orientation))
            rays = np.c_[und, np.ones(len(und))] @ np.linalg.inv(self.fisheye["Knew"]).T
            # re-distort like the official SoccerTrack v2 code: project normalised rays through (K, D)
            guess, _ = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3), np.zeros((3, 1)), np.zeros((3, 1)),
                                                 self.fisheye["K"], self.fisheye["D"])
            guess = guess.reshape(-1, 2)
        x = guess.copy()
        eps = 0.5
        for _ in range(iterations):
            f = self.image_to_pitch(x) - target
            fx = (self.image_to_pitch(x + [eps, 0]) - self.image_to_pitch(x - [eps, 0])) / (2 * eps)
            fy = (self.image_to_pitch(x + [0, eps]) - self.image_to_pitch(x - [0, eps])) / (2 * eps)
            J = np.stack([fx, fy], axis=2)  # [N, 2(out), 2(in)]
            try:
                step = np.linalg.solve(J, f[..., None])[..., 0]
            except np.linalg.LinAlgError:
                break
            step = np.where(np.isfinite(step), np.clip(step, -50, 50), 0.0)  # trust region: <= 50 px per iteration
            x = x - step
            if np.nanmax(np.abs(step)) < 1e-3:
                break
        return x

    def describe(self) -> dict[str, Any]:
        info = {"method": self.method, "calibration_id": self.calibration_id, "orientation": self.orientation,
                "image_size": self.image_size, "poly_degree": self.poly_degree, "poly_ridge": self.poly_ridge}
        if self.fisheye is not None:
            info["fisheye"] = {"K": self.fisheye["K"].tolist(), "D": self.fisheye["D"].ravel().tolist(),
                               "Knew": self.fisheye["Knew"].tolist(), "rms_px": self.fisheye["rms_px"],
                               "flags": self.fisheye["flags"]}
        if self.h_undistorted_to_corner is not None:
            info["h_undistorted_to_corner"] = self.h_undistorted_to_corner.tolist()
        if self.matrix is not None:
            info["matrix"] = self.matrix.tolist()
            info["matrix_output"] = self.matrix_output
        info.update(self.details)
        return info


def fit_mapping(calibration: dict[str, Any], method: str | None = None, poly_degree: int = 3,
                poly_ridge: float = 0.1, ransac_seed: int = 0) -> PitchMapping:
    """Fit a declared mapping method (see ``METHODS``) to a calibration from :func:`load_calibration`.

    A calibration may instead carry ``image_to_pitch_matrix`` (3x3) for the 'matrix' method; its output frame is
    ``matrix_output`` ('canonical' by default for such declared matrices, as in the synthetic contract cases).
    """
    import numpy as np

    if not isinstance(calibration, dict):
        raise TypeError("calibration must be a dict from load_calibration (or a declared matrix calibration)")
    if method is None:
        method = calibration.get("method") or ("matrix" if "image_to_pitch_matrix" in calibration
                                               else "fisheye_homography_poly")
    if method not in METHODS:
        raise ValueError(f"unknown mapping method {method!r}; declared: {METHODS}")
    orientation = calibration.get("orientation") or {"y0_touchline_at_image_top": True, "x0_goal_at_image_left": True}
    cid = calibration.get("calibration_id", "unnamed")
    size = calibration.get("image_size")
    if method == "matrix":
        M = np.asarray(calibration["image_to_pitch_matrix"], dtype=float)
        if M.shape != (3, 3) or not np.isfinite(M).all() or abs(np.linalg.det(M)) < 1e-12:
            raise ValueError("image_to_pitch_matrix must be a finite invertible 3x3 matrix")
        return PitchMapping(method, cid, orientation, size, matrix=M,
                            matrix_output=calibration.get("matrix_output", "canonical"))
    import cv2

    pitch, image = calibration["pitch_corner_m"], calibration["image_px"]
    if len(pitch) < 6:
        raise ValueError("at least 6 landmarks are required")
    if method == "raw_homography":
        H, _ = cv2.findHomography(image.astype(np.float64), pitch.astype(np.float64), 0)
        return PitchMapping(method, cid, orientation, size, matrix=H, matrix_output="corner")
    if size is None:
        raise ValueError("image_size is required for the fisheye model (decode the video to obtain it)")
    fish = fit_fisheye(pitch, image, size)
    und = _undistort(image, fish)
    if method == "official_homography":
        H = calibration.get("homography_pitch_to_undistorted")
        details = {"homography_source": "released <match>_homography.npy"}
        if H is None:  # refit with the official procedure (RANSAC 5 px, pitch -> undistorted), seeded
            cv2.setRNGSeed(ransac_seed)
            H, _ = cv2.findHomography(pitch.astype(np.float32), und.astype(np.float32), cv2.RANSAC, 5.0)
            details = {"homography_source": f"refit with official procedure (RANSAC 5 px, seed {ransac_seed})"}
        return PitchMapping(method, cid, orientation, size, fisheye=fish,
                            h_undistorted_to_corner=np.linalg.inv(np.asarray(H, dtype=float)), details=details)
    H_i2p, _ = cv2.findHomography(und, pitch.astype(np.float64), 0)
    mapping = PitchMapping("fisheye_homography", cid, orientation, size, fisheye=fish, h_undistorted_to_corner=H_i2p)
    if method == "fisheye_homography":
        return mapping
    residual = pitch - mapping._corner_base(image)
    A = _poly_features(image, poly_degree, size)
    coef = np.linalg.solve(A.T @ A + poly_ridge * np.eye(A.shape[1]), A.T @ residual)
    mapping.method, mapping.poly_degree, mapping.poly_ridge, mapping.poly_coef = method, poly_degree, poly_ridge, coef
    return mapping


def landmark_errors(mapping: PitchMapping, calibration: dict[str, Any]) -> "np.ndarray":
    """In-sample landmark error in metres (Euclidean, canonical frame) for every landmark."""
    import numpy as np

    truth = corner_to_canonical(calibration["pitch_corner_m"], mapping.orientation)
    return np.linalg.norm(mapping.image_to_pitch(calibration["image_px"]) - truth, axis=1)


def leave_one_out_error(calibration: dict[str, Any], method: str | None = None, **fit_kwargs: Any) -> "np.ndarray":
    """Per-landmark error (metres) when each landmark is held out and the WHOLE model is refitted.

    This is a sensitivity estimate on the annotation set, not independent validation: the held-out landmark lies on
    the same painted lines as its neighbours. A failed refit (e.g. CALIB_CHECK_COND) yields NaN for that landmark.
    For 'official_homography' the released homography cannot be refitted without the point, so the official
    RANSAC procedure is re-run per fold.
    """
    import numpy as np

    method = method or calibration.get("method") or "fisheye_homography_poly"
    if method == "matrix":
        raise ValueError("a declared matrix has no landmarks to hold out")
    pitch, image = calibration["pitch_corner_m"], calibration["image_px"]
    errors = np.full(len(pitch), np.nan)
    for i in range(len(pitch)):
        keep = np.ones(len(pitch), dtype=bool)
        keep[i] = False
        fold = dict(calibration, pitch_corner_m=pitch[keep], image_px=image[keep],
                    homography_pitch_to_undistorted=None)
        try:
            m = fit_mapping(fold, method, **fit_kwargs)
        except Exception:  # cv2.error from CALIB_CHECK_COND, singular fits
            continue
        truth = corner_to_canonical(pitch[i:i + 1], m.orientation)
        errors[i] = float(np.linalg.norm(m.image_to_pitch(image[i:i + 1]) - truth))
    return errors


def mapping_regularity(mapping: PitchMapping, calibration: dict[str, Any], step_px: int = 16) -> dict[str, Any]:
    """Check the mapping is fold-free and locally smooth over the image region covering the landmarks.

    Evaluates the Jacobian of image->pitch on a grid inside the landmarks' convex hull (dilated by 20 px). A valid
    mapping keeps one Jacobian sign everywhere (no folds). Also reports local scale (metres per pixel) range.
    """
    import cv2
    import numpy as np

    hull = cv2.convexHull(calibration["image_px"].astype(np.float32))
    x0, y0 = calibration["image_px"].min(0)
    x1, y1 = calibration["image_px"].max(0)
    gx, gy = np.meshgrid(np.arange(x0, x1, step_px), np.arange(y0, y1, step_px))
    pts = np.c_[gx.ravel(), gy.ravel()]
    inside = np.array([cv2.pointPolygonTest(hull, (float(a), float(b)), True) >= -20 for a, b in pts])
    pts = pts[inside]
    e = 0.5
    fx = (mapping.image_to_pitch(pts + [e, 0]) - mapping.image_to_pitch(pts - [e, 0])) / (2 * e)
    fy = (mapping.image_to_pitch(pts + [0, e]) - mapping.image_to_pitch(pts - [0, e])) / (2 * e)
    det = fx[:, 0] * fy[:, 1] - fx[:, 1] * fy[:, 0]
    scale = np.sqrt(np.abs(det))
    finite = np.isfinite(det)
    signs = np.sign(det[finite])
    fold_free = bool(finite.all() and (np.all(signs > 0) or np.all(signs < 0)))
    return {"grid_points": int(len(pts)), "fold_free": fold_free, "nonfinite": int((~finite).sum()),
            "metres_per_px_min": float(np.nanmin(scale)), "metres_per_px_median": float(np.nanmedian(scale)),
            "metres_per_px_max": float(np.nanmax(scale))}


def foot_points(tracks: "pd.DataFrame") -> "np.ndarray":
    """Bottom-centre of each box (x + w/2, y + h) in pixels."""
    import numpy as np

    return np.c_[tracks["x"].to_numpy(float) + tracks["w"].to_numpy(float) / 2,
                 tracks["y"].to_numpy(float) + tracks["h"].to_numpy(float)]


def project_tracks(tracks: "pd.DataFrame", mapping: PitchMapping,
                   pitch_size_m: tuple[float, float] = (PITCH_LENGTH_M, PITCH_WIDTH_M),
                   image_size: tuple[int, int] | None = None, border_px: float = 1.0,
                   truncation_ratio: float | None = 0.7, height_window: int = 25
                   ) -> tuple["pd.DataFrame", "pd.DataFrame"]:
    """Project Track rows to the canonical PitchTrack table and a rejection sidecar.

    * Non-finite or out-of-pitch projections are OMITTED from the canonical table (the contract forbids NaN and
      out-of-bounds values even at quality 0) and recorded in the sidecar with a reason. Positions are never clipped.
    * ``quality = 1`` for an in-pitch projection of a box whose bottom edge is inside the image; ``quality = 0``
      when the box touches the image border (within ``border_px``), or when it is TRUNCATED: shorter than
      ``truncation_ratio`` x the running median height of the same track (centred window of ``height_window`` rows).
      A truncated box (e.g. an occluded player annotated as upper body only) has its bottom edge above the feet;
      on the far touchline one pixel can be ~0.4 m, so such rows must not drive kinematics.
    """
    import numpy as np
    import pandas as pd

    from soccertrack.contracts import PITCH_TRACK_COLUMNS

    length, width = pitch_size_m
    if (length, width) != (PITCH_LENGTH_M, PITCH_WIDTH_M):
        raise ValueError("canonical PitchTrack is fixed to 105 x 68 m; other sizes need a lead-reviewed extension")
    image_size = image_size or mapping.image_size
    if tracks is None or len(tracks) == 0:
        empty = pd.DataFrame({c: pd.Series(dtype="int64" if c in ("frame", "track_id", "quality") else "float64")
                              for c in PITCH_TRACK_COLUMNS})
        return empty, pd.DataFrame(columns=["frame", "track_id", "reason", "x_m", "y_m"])
    feet = foot_points(tracks)
    xy = mapping.image_to_pitch(feet)
    finite = np.isfinite(xy).all(axis=1)
    inside = finite & (np.abs(xy[:, 0]) <= length / 2) & (np.abs(xy[:, 1]) <= width / 2)
    quality = np.ones(len(tracks), dtype=np.int64)
    if image_size is not None:
        w, h = image_size
        x, y, bw, bh = (tracks[c].to_numpy(float) for c in ("x", "y", "w", "h"))
        touches = (x <= border_px) | (x + bw >= w - border_px) | (y + bh >= h - border_px)
        quality[touches] = 0
    if truncation_ratio is not None and len(tracks) > 0:
        h = pd.Series(tracks["h"].to_numpy(float), index=tracks.index)
        order = tracks.sort_values(["track_id", "frame"], kind="mergesort").index
        med = (h.loc[order].groupby(tracks.loc[order, "track_id"].to_numpy())
               .transform(lambda v: v.rolling(height_window, center=True, min_periods=1).median()))
        truncated = (h < truncation_ratio * med.reindex(h.index)).to_numpy()
        quality[truncated] = 0
    frames = tracks["frame"].to_numpy(np.int64)
    ids = tracks["track_id"].to_numpy(np.int64)
    pitch_df = pd.DataFrame({"frame": frames[inside], "track_id": ids[inside],
                             "x_m": np.round(xy[inside, 0], 2), "y_m": np.round(xy[inside, 1], 2),
                             "quality": quality[inside]})
    # rounding to 2 decimals can only move a value by 0.005 m; keep it inside the closed bounds
    pitch_df["x_m"] = pitch_df["x_m"].clip(-length / 2, length / 2)
    pitch_df["y_m"] = pitch_df["y_m"].clip(-width / 2, width / 2)
    pitch_df = pitch_df.sort_values(["frame", "track_id"], kind="mergesort").reset_index(drop=True)
    rejected = ~inside
    reasons = np.where(finite[rejected], "out_of_pitch", "nonfinite_projection")
    rej = pd.DataFrame({"frame": frames[rejected], "track_id": ids[rejected], "reason": reasons,
                        "x_m": xy[rejected, 0], "y_m": xy[rejected, 1]})
    return pitch_df, rej


def to_pitch(tracks: "pd.DataFrame", mapping: Any, pitch_size_m: tuple[float, float]) -> "pd.DataFrame":
    """Map foot points to metres; quality = 1 inside the pitch with a fully visible box, 0 at the image border.

    Out-of-pitch / non-finite rows are omitted; the rejection table is attached as ``result.attrs['rejections']``.
    ``mapping`` is a :class:`PitchMapping` or a calibration dict accepted by :func:`fit_mapping`.
    """
    if not isinstance(mapping, PitchMapping):
        mapping = fit_mapping(mapping)
    pitch_df, rejections = project_tracks(tracks, mapping, pitch_size_m)
    pitch_df.attrs["rejections"] = rejections
    return pitch_df
