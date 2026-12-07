"""
Camera model: Convert pixels into metric 3d (meters) so vehicle can calculate
real stopping distances

Coordinate conventions
----------------------
Image: u right, v down, origin top-left.
Camera frame: x right, y down, z forward along the optical axis.
World frame: same axes, origin at the camera, ground plane at y = +height_m.
The camera is pitched down by `pitch_deg` (positive == looking at the road).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(slots=True)
class CameraModel:
    """
    Intrinsics and mounting geometry for a single forward camera.

    Attributes:
        fx, fy: focal length in pixels.
        cx, cy: principal point in pixels.
        width, height: image size these intrinsics are expressed in.
        height_m: mounting height above the ground plane, metres.
        pitch_deg: downward tilt from horizontal, degrees.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    height_m: float = 1.25
    pitch_deg: float = 0.0

    # ---------------------------------------------------------------- build


    # as we dont know the FOV of random dashcam data we need to calculate it:
    # ---------------------------------------------------------------------
    # FOCAL LENGTH (fx) FROM HORIZONTAL FIELD OF VIEW (hfov):
    #
    # Half of the horizontal sensor forms a right-angled triangle:
    #
    #                      /|
    #                    /  |
    #                  /    |  Opposite = (width / 2)
    #            fx  /      |
    #              / hfov/2 |
    #      Camera ──────────┼── (Optical Axis)
    #              Adjacent = fx
    #
    # Using right-triangle trigonometry:
    #   tan(hfov / 2) = Opposite / Adjacent = (width / 2) / fx
    #
    # Solving for focal length fx:
    #   fx = (width / 2) / tan(hfov / 2)
    # ---------------------------------------------------------------------
    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov_deg: float = 60.0,
        *,
        height_m: float = 1.25,
        pitch_deg: float = 0.0,
    ) -> CameraModel:
        """Approximate intrinsics from a horizontal field of view.

        Use this only as a starting point for public dashcam footage, where
        the true intrinsics are unknown. It assumes square pixels, zero lens
        distortion, and a centred principal point -- all of which are wrong to
        some degree, so treat absolute distances from an FOV-derived model as
        having tens of percent of error. Replace it with a real checkerboard
        calibration the moment you own the camera.
        """
        if not 0 < hfov_deg < 180:
            raise ValueError("hfov_deg must be in (0, 180)")
        fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(
            fx=fx,
            fy=fx,  # square pixels
            cx=width / 2.0,
            cy=height / 2.0,
            width=width,
            height=height,
            height_m=height_m,
            pitch_deg=pitch_deg,
        )

    def scaled(self, new_width: int, new_height: int) -> CameraModel:
        """
        Compute scale multipliers based on how much the image has been scaled
        Update the camera variables accordingly and return a new CameraModel with the updated values.
        """
        sx = new_width / self.width
        sy = new_height / self.height
        return CameraModel(
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            width=new_width,
            height=new_height,
            height_m=self.height_m,
            pitch_deg=self.pitch_deg,
        )

    # ------------------------------------------------------------- geometry

    @property
    def horizon_v(self) -> float:
        """Image row of the horizon. Rows above it never intersect the ground."""
        # cy = optical center of camera, fy = focal length in pixels, pitch_deg = downward tilt of camera
        return self.cy - self.fy * math.tan(math.radians(self.pitch_deg))

    def min_ground_range_m(self, margin_px: float = 4.0) -> float:
        """Closest ground point this camera can actually see.

        Anything nearer than this has its base below the bottom of the frame,
        so no range estimator can measure it. The value depends only on
        mounting height, pitch and focal length.
        """
        v_bottom = self.height - margin_px
        z = self.distance_from_ground(self.cx, v_bottom)
        return z if z is not None else float("inf")

    def distance_from_height(self, pixel_height: float, real_height_m: float) -> float | None:
        # Estimates distance based on how tall an object appears on screen.
        # Uses the pinhole principle (objects look smaller the further they are):
        # Distance = (camera_zoom * real_height) / pixel_height
        if pixel_height <= 1e-6 or real_height_m <= 0:
            return None
        return (self.fy * real_height_m) / pixel_height

    def ground_point(self, u: float, v: float) -> tuple[float, float] | None:
        # Traces a line from the camera through a pixel (where feet or tires touch the road) down to the pavement.
        # Returns (lateral_x_meters, forward_z_meters):
        #   - lateral_x: meters left (-) or right (+) of car center (checks if object is in our lane vs sidewalk)
        #   - forward_z: meters ahead down the road (used for stopping distance and collision timing)
        # Returns None if the pixel is at/above the horizon (points at the sky, so it never touches the ground).
        theta = math.radians(self.pitch_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        # Ray direction in camera coords.
        dx = (u - self.cx) / self.fx
        dy = (v - self.cy) / self.fy
        dz = 1.0

        # Rotate into the world frame (pitch down about the x axis).
        wy = cos_t * dy + sin_t * dz
        wz = -sin_t * dy + cos_t * dz

        if wy <= 1e-9:  # at or above the horizon: no ground intersection
            return None

        t = self.height_m / wy
        forward = t * wz
        if forward <= 0:  # behind the camera
            return None
        return (t * dx, forward)

    def project_ground(self, x: float, z: float) -> tuple[float, float] | None:
        # Reverse of ground_point: a point on the road (x metres sideways, z metres ahead) -> pixel (u, v).
        # Used to draw lanes and the driving path, and to build the bird's-eye view for lane detection.
        # Returns None if the point is behind the camera.
        theta = math.radians(self.pitch_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        # Rotate the world point back into camera coords (undo the pitch).
        y_c = cos_t * self.height_m - sin_t * z
        z_c = sin_t * self.height_m + cos_t * z
        if z_c <= 1e-6:
            return None
        return (self.cx + self.fx * x / z_c, self.cy + self.fy * y_c / z_c)

    def distance_from_ground(self, u: float, v: float) -> float | None:
        """Forward range to a point standing on the ground plane."""
        pt = self.ground_point(u, v)
        return None if pt is None else pt[1]
