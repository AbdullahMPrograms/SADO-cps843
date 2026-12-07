"""
Single file to define the data types used throughout the pipeline, keeps the
data structures consistent across modules.

Frame -> Detection -> Track -> RangedObject -> PerceptionOutput
(BBox sits inside all of them)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

# --------------------------------------------------------------------------
# BBox
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class BBox:
    """Bound Box in pixel coordinates, origin = top-left."""

    x1: float   # left edge
    y1: float   # top edge
    x2: float   # right edge
    y2: float   # bottom edge

    @property
    def width(self) -> float:
        """Width in pixels."""
        return self.x2 - self.x1 #Recompute width on every box access to avoid stale values (cant disagree with x1,x2)
    
    @property
    def height(self) -> float:
        """Height in pixels.

        This is the primary scale cue for the whole depth stack. We prefer it
        over width or area because height survives partial lateral occlusion
        and does not change when a pedestrian swings their arms.
        """
        return self.y2 - self.y1    # bottom - top, used for distance determination

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height) # must use max to avoid negative area for invalid boxes (catastrophic for iou)

    #Define cx and cy as the center coordinates of the bounding box, needed to compare box as if moves (if a box moves, its center should move too)
    #Preferred over using x1, y1, x2, y2 directly for move calculations because its the only element that says still when an object approches the camera (the box will get bigger but the center will stay the same)
    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0
    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Middle of the bottom edge, in pixels.

        For an object standing on the ground, this is where it touches the
        road. Two separate parts of the system need that point:

        * the ground-plane range estimator, which turns the row number into
          metres: the further below the horizon, the nearer the object;
        * the corridor test, which turns the column number into a lateral
          offset: is this object in our lane, or beside it?
        """
        return (self.center_x, self.y2)

    # Intersection over Union of two boxes, used to determine if a box in the current frame is the same as a box in the previous frame.
    # Object Detection has no memory, but we need to keep track of objects across frames. The IOU is used to determine if a box in the current frame is the same as a box in the previous frame. If the IOU is above a certain threshold, we consider it the same object and update its track.
    # I/U = 1 = same object, I/U = 0 = different object, in between 0-1 it means the object may or not may be the same object, higher score = more chance same object
    def iou(self, other: BBox) -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2) #return box coordinates


# --------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------
@dataclass(slots=True)
class Frame:
    """A single image from the camera, with a timestamp and index."""

    index: int  # number pictures in order
    t_capture: float # seconds since start of stream, used for TTC calculations
    image: np.ndarray  # HxWx3, BGR (OpenCV convention), array = pixels

    @property
    def height(self) -> int:
        return int(self.image.shape[0]) #height of image = num rows

    @property
    def width(self) -> int:
        return int(self.image.shape[1]) #width of image= num columns

# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Detection:
    """A single stateless detection from the object detector."""

    bbox: BBox  #each detection has a bounding box
    class_id: int   #class id of the detected object, used to determine the type of object detected in number (0=pedestrian, 5=bus, etc)
    class_name: str #class name of the detected object, used to determine the type of object detected in string (pedestrian, bus, etc)
    confidence: float


# --------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------
@dataclass(slots=True)
class Track:
    """A single object tracked across multiple frames."""

    track_id: int   #unique identifier for the track, used to keep track of an object across frames
    bbox: BBox
    class_id: int
    class_name: str
    confidence: float
    age: int = 0  # frames since first seen
    hits: int = 0  # frames in which this track was matched to a detection
    time_since_update: int = 0  # frames since last matched (>0 means coasting)

    @property
    def is_coasting(self) -> bool:
        """
        Detector may have missed this object in the current frame, but we still have a track for it. This is important for TTC calculations, 
        as we need to know if the object is still present in the scene or not. If the object is coasting, we can still use its last known position 
        and velocity to estimate its TTC.
        """
        return self.time_since_update > 0


# --------------------------------------------------------------------------
# Range / depth
# --------------------------------------------------------------------------
class RangeMethod(str, Enum):
    """
    Keep track of how the distance estimate for an object was derived, so we can evaluate each method separately.
    """

    KNOWN_SIZE = "known_size"  # Distance came from the object's assumed real height
    GROUND_PLANE = "ground_plane"  # Distance came from where its feet meet the road
    FUSED = "fused"  # both methods combined
    NONE = "none"   # No distance at all


@dataclass(slots=True)
class RangedObject:
    """Annotate a tracked object with its distance and TTC estimates."""

    track: Track

    # Distance to the object in meters.
    distance_m: float | None = None
    # Which method was used to derive the distance, default to none
    distance_method: RangeMethod = RangeMethod.NONE
    # Per-method values retained so evaluation can score them separately.
    distance_by_method: dict[str, float] = field(default_factory=dict)

    # Closing speed along the optical axis. Positive == getting closer.
    # Used for tracking speed visually and for debug, not used for any stopping
    closing_speed_mps: float | None = None

    # Time to collision. The scale-change (looming) estimate needs no
    # calibration at all, which is why it is tracked separately from any
    # distance-derived TTC: it is the one signal that still works when the
    # camera is uncalibrated or the object size prior is wrong.
    ttc_s: float | None = None
    ttc_from_scale_s: float | None = None

    # How much the box grew since previous frame
    scale_ratio: float | None = None

    # Is the object inside the vehicle path?
    in_path: bool = False

# --------------------------------------------------------------------------
# Lanes
# --------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class LaneLine:
    """One lane boundary on the road, as a curve in metres (not pixels).

    x = a*z^2 + b*z + c, where z is metres ahead and x is metres right (+)
    or left (-) of the camera. c = offset beside us now, b = heading, a = bend.
    """

    a: float
    b: float
    c: float
    # Fraction of search windows that found paint. 0.0 means this line was not
    # seen, it was inferred from the other line and the lane width.
    confidence: float

    def x_at(self, z: float) -> float:
        return (self.a * z + self.b) * z + self.c


@dataclass(frozen=True, slots=True)
class LaneEstimate:
    """The lane we drive in: a left and a right boundary, both in metres."""

    left: LaneLine
    right: LaneLine
    z_min: float  # nearest metres ahead the fit is valid for
    z_max: float  # furthest metres ahead the fit is valid for
    coasting: int = 0  # frames since paint was last measured (>0 = predicted)

    def width_at(self, z: float) -> float:
        return self.right.x_at(z) - self.left.x_at(z)

    def centre_at(self, z: float) -> float:
        return (self.left.x_at(z) + self.right.x_at(z)) / 2.0

    def path_x_at(self, z: float) -> float:
        """Where our car will be sideways at z, if it follows the lane shape.

        The car keeps its present offset from the lane centre, so the path is
        the centre line shifted to pass through x = 0 at z = 0 (our position).
        """
        return self.centre_at(z) - self.centre_at(0.0)

    def offset_m(self, z: float) -> float:
        """Lane-centre offset at z metres ahead. + = the centre is right of the car, so steer right."""
        return self.centre_at(z)

    def heading_deg(self, z_near: float, z_far: float) -> float:
        """Direction of the lane centre between two distances. + = the lane points right of the car."""
        return math.degrees(math.atan((self.centre_at(z_far) - self.centre_at(z_near)) / (z_far - z_near)))


# --------------------------------------------------------------------------
# Decision
# --------------------------------------------------------------------------
class HazardLevel(str, Enum):
    CLEAR = "clear"
    MONITOR = "monitor"  # something tracked, no threat yet
    CAUTION = "caution"  # closing, slow down
    BRAKE = "brake"  # imminent, full stop
    UNKNOWN = "unknown"  # sensor/pipeline failure -> fail safe


class Action(str, Enum):
    CRUISE = "cruise"
    SLOW = "slow"
    STOP = "stop"
    SWERVE_LEFT = "swerve_left" #unused for now, SADO v1 is brake-assist for now
    SWERVE_RIGHT = "swerve_right"


@dataclass(slots=True)
class PerceptionOutput:
    """
    The output of the perception pipeline for a single frame, including all
    tracked objects, their ranges and TTCs, and the overall hazard level and
    recommended action.
    """

    frame_index: int
    t_capture: float
    t_emit: float  # t_emit - t_capture == end-to-end pipeline latency

    objects: list[RangedObject] # List of all objects detected and tracked with their distance and times
    hazard: HazardLevel
    action: Action

    min_ttc_s: float | None = None
    min_distance_m: float | None = None
    primary_track_id: int | None = None

    # Ego lane, or None when no lane was found (the straight corridor is used).
    lanes: LaneEstimate | None = None

    # Why this decision was made: for the overlay, and debugging.
    reason: str = ""
    """ex:
    "person#85 ttc=1.44s d=10.7m"
    "holding brake (3/8 clear frames)"
    "sensor gap of 1000ms exceeds 500ms"
    """

    # How many ms each stage took, ex: {"detect": 20.5, "track": 0.4, "range": 1.3, "decide": 0.0, "total": 22.3}
    stage_ms: dict[str, float] = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        return (self.t_emit - self.t_capture) * 1000.0

    def to_json_dict(self) -> dict[str, Any]:
        """Serialisable form for logging and for the control-side transport."""
        return {
            "frame_index": self.frame_index,
            "t_capture": round(self.t_capture, 6),
            "t_emit": round(self.t_emit, 6),
            "latency_ms": round(self.latency_ms, 2),
            "hazard": self.hazard.value,
            "action": self.action.value,
            "min_ttc_s": self.min_ttc_s,
            "min_distance_m": self.min_distance_m,
            "primary_track_id": self.primary_track_id,
            "reason": self.reason,
            "stage_ms": {k: round(v, 2) for k, v in self.stage_ms.items()},
            "lanes": None if self.lanes is None else {
                "left": [round(v, 5) for v in (self.lanes.left.a, self.lanes.left.b, self.lanes.left.c)],
                "right": [round(v, 5) for v in (self.lanes.right.a, self.lanes.right.b, self.lanes.right.c)],
                "confidence": [round(self.lanes.left.confidence, 2), round(self.lanes.right.confidence, 2)],
                "coasting": self.lanes.coasting,
            },
            "objects": [
                {
                    "track_id": o.track.track_id,
                    "class": o.track.class_name,
                    "conf": round(o.track.confidence, 3),
                    "bbox": [round(v, 1) for v in o.track.bbox.as_tuple()],
                    "coasting": o.track.is_coasting,
                    "distance_m": o.distance_m,
                    "distance_method": o.distance_method.value,
                    "ttc_s": o.ttc_s,
                    "ttc_from_scale_s": o.ttc_from_scale_s,
                    "in_path": o.in_path,
                }
                for o in self.objects
            ],
        }
