"""Match what the system reported against what was really there.

Every evaluation asks the same question first: "this label says a car was at
13.7 m; did the system report that car, and if so what distance did it give?"

Answering it needs a rule for deciding that a reported object and a labelled
object are the same thing. That rule lived copied into three separate scripts,
which meant three places to change and no test covering any of them. It lives
here instead.

The rule
--------
A reported object matches a label when:
  1. the classes agree,
  2. its box height is within a factor of SIZE_RATIO_MAX of the height the
     label projects to, and
  3. their horizontal image positions are close enough.

The column tolerance scales with the object's apparent width, so a wide nearby
car is allowed more slack than a narrow distant one.

Rule 2 was added after horizontal position alone proved not to be enough
(EXPERIMENTS.md M4). When the detector missed a near car, a distant car in the
same image column could satisfy its label, and the distant car's correct range
was then scored as a 600% error against the near one. A real match has a height
ratio near 1.0; a factor of 3 rejects only pairs that cannot be the same object.

Matching is greedy and one-to-one: each report can satisfy at most one label.
Wrong-sized reports are removed before the nearest column is chosen, so a
correct report slightly further away in the image can still win.

Same-kind pass (EXPERIMENTS.md M5)
----------------------------------
Rule 1 is strict about names that KITTI and COCO draw differently. KITTI's
"Van" is mapped to COCO car and "Cyclist" to bicycle (datasets/kitti.py); YOLO
calls a van a truck and often boxes only a cyclist's rider, as a person. Both
were scored as misses although the object was found. `rematch_same_kind` is a second pass over what the exact pass left: a
missed label may take an unused report of the same kind of road user (on foot
or two wheels, or a vehicle), under rules 2 and 3 unchanged. Exact matches are
made first and keep priority, so every exact-class number stays as it was.
Signs, lights and animals have no kind and only ever match exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

from sado.core.types import RangedObject
from sado.datasets.kitti import GtObject
from sado.depth.camera import CameraModel

# Smallest tolerance in pixels, used when an object is far away and narrow.
MIN_TOLERANCE_PX = 40.0

# Tolerance as a fraction of the object's projected width.
WIDTH_TOLERANCE_FRAC = 0.6

# Largest believable ratio between a report's box height and the label's projected height, either way.
# Set from geometry before looking at results: truncation, occlusion and pose stay well inside 3x.
SIZE_RATIO_MAX = 3.0

# Kinds of road user for the same-kind pass. Set from what each class is, before looking at results.
ROAD_USER_KIND: dict[str, str] = {
    "person": "on foot or two wheels",
    "bicycle": "on foot or two wheels",
    "motorcycle": "on foot or two wheels",
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "train": "vehicle",
}


@dataclass(slots=True)
class Match:
    """One labelled object paired with the report that found it."""

    truth: GtObject
    reported: RangedObject
    pixel_error: float  # how far apart their image columns were


@dataclass(slots=True)
class MatchResult:
    matches: list[Match]
    missed: list[GtObject]  # labelled but not reported
    n_reported: int  # total reports this frame, matched or not

    @property
    def n_extra(self) -> int:
        """Reports that matched no label.

        This is an UPPER BOUND on false positives, not a count of them. KITTI
        does not label every object in view, so a correct detection of an
        unlabelled object lands here too.
        """
        return self.n_reported - len(self.matches)


def project_column(truth: GtObject, camera: CameraModel) -> float:
    """Image column where a labelled object's centre should appear."""
    return camera.cx + camera.fx * truth.x_m / truth.z_m


def project_height(truth: GtObject, camera: CameraModel) -> float | None:
    """Box height in pixels a labelled object should have. None if the label has no height."""
    if truth.height_m <= 0 or truth.z_m <= 0:
        return None
    return camera.fy * truth.height_m / truth.z_m


def plausible_size(obj: RangedObject, truth: GtObject, camera: CameraModel) -> bool:
    """True when the report's box could be this labelled object, judged by height alone."""
    expected = project_height(truth, camera)
    if expected is None:
        return True  # nothing to compare against
    ratio = obj.track.bbox.height / expected
    return 1.0 / SIZE_RATIO_MAX <= ratio <= SIZE_RATIO_MAX


def same_class(reported_class: str, truth_class: str) -> bool:
    return reported_class == truth_class


def same_kind(reported_class: str, truth_class: str) -> bool:
    """True when both classes are the same kind of road user. Classes with no kind never qualify."""
    kind = ROAD_USER_KIND.get(truth_class)
    return kind is not None and ROAD_USER_KIND.get(reported_class) == kind


def match_frame(
    truths: list[GtObject],
    reported: list[RangedObject],
    camera: CameraModel,
    *,
    classes_agree=same_class,
) -> MatchResult:
    """Pair labelled objects with reported objects for one frame.

    Args:
        truths: labelled objects, already filtered to the ones that count.
        reported: what the pipeline produced for this frame.
        camera: used to project labels into the image.
        classes_agree: rule 1. Exact class by default; `rematch_same_kind` passes `same_kind`.

    Returns:
        A MatchResult holding the pairs, the misses, and the report count.

    Example:
        A label says "person at x=+1.6 m, z=6.1 m". That projects to column
        800. A reported person whose box centre is at column 815 matches, if
        the tolerance at that range is at least 15 px.
    """
    matches: list[Match] = []
    missed: list[GtObject] = []
    used: set[int] = set()

    for truth in truths:
        u_truth = project_column(truth, camera)

        best_index: int | None = None
        best_error = float("inf")
        for i, obj in enumerate(reported):
            if i in used or not classes_agree(obj.track.class_name, truth.coco_class):
                continue
            if not plausible_size(obj, truth, camera):
                continue
            error = abs(obj.track.bbox.center_x - u_truth)
            if error < best_error:
                best_error, best_index = error, i

        tolerance = max(
            MIN_TOLERANCE_PX,
            WIDTH_TOLERANCE_FRAC * camera.fx * truth.width_m / truth.z_m,
        )
        if best_index is None or best_error > tolerance:
            missed.append(truth)
            continue

        used.add(best_index)
        matches.append(Match(truth=truth, reported=reported[best_index], pixel_error=best_error))

    return MatchResult(matches=matches, missed=missed, n_reported=len(reported))


def rematch_same_kind(
    result: MatchResult,
    reported: list[RangedObject],
    camera: CameraModel,
) -> list[Match]:
    """Second pass: labels the exact pass missed, against the reports it left unused, by kind of road user.

    Returns only the new pairs. Exact recall is len(result.matches); same-kind recall adds len(returned).
    Example: a "Cyclist" label (COCO bicycle) and an unused "person" box over the rider, right size and column.
    """
    used = {id(m.reported) for m in result.matches}
    leftover = [obj for obj in reported if id(obj) not in used]
    return match_frame(result.missed, leftover, camera, classes_agree=same_kind).matches


def relevant_truths(
    truths: list[GtObject],
    *,
    max_lateral_m: float = 12.0,
    min_range_m: float = 1.0,
    max_truncation: float = 0.5,
    require_unoccluded: bool = False,
    detectable_classes: frozenset[str] | None = None,
) -> list[GtObject]:
    """Keep only the labels the system can fairly be scored on.

    Excluded, with reasons:
      * Classes the detector cannot produce. KITTI labels a "Misc" category
        and others with no COCO equivalent. Counting them against recall
        punishes the system for not detecting a class it has never heard of,
        which understated the real score.
      * Far off to the side. Outside the useful view, so missing one is not a
        fault of the detector.
      * Very close or behind. The geometry is invalid there.
      * Heavily truncated by the frame edge. The label describes an object
        that is only partly visible, so its size and position are unreliable.

    Args:
        require_unoccluded: also drop objects KITTI marks as occluded. Used
            when fitting parameters, where bad samples corrupt the result, but
            NOT when measuring recall, where hiding hard cases would flatter
            the score.
        detectable_classes: the class names the detector can emit. Defaults to
            SADO's standard set.
    """
    from sado.detect.base import DEFAULT_CLASSES

    allowed = detectable_classes if detectable_classes is not None else frozenset(DEFAULT_CLASSES)

    out = []
    for g in truths:
        if g.coco_class not in allowed:
            continue
        if g.z_m <= min_range_m:
            continue
        if abs(g.x_m) >= max_lateral_m:
            continue
        if g.truncated >= max_truncation:
            continue
        if require_unoccluded and g.occluded != 0:
            continue
        out.append(g)
    return out
