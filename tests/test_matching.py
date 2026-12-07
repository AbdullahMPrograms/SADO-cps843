"""Tests for ground-truth matching.

This code decides which reported objects count as correct, so every accuracy
number in the project depends on it. It used to be copied into three scripts
with no test at all.
"""

from __future__ import annotations

from sado.core.types import BBox, RangedObject, Track
from sado.datasets.kitti import GtObject
from sado.depth.camera import CameraModel
from sado.eval.matching import match_frame, project_column, relevant_truths, rematch_same_kind, same_kind


def camera() -> CameraModel:
    return CameraModel.from_fov(1242, 375, hfov_deg=81.4, height_m=1.65)


def truth(x_m=0.0, z_m=15.0, cls="car", width=1.8, trunc=0.0, occ=0) -> GtObject:
    return GtObject(
        frame=0, track_id=1, kitti_class=cls.title(), coco_class=cls,
        x_m=x_m, z_m=z_m, height_m=1.5, width_m=width, length_m=4.0,
        occluded=occ, truncated=trunc,
    )


def report(u: float, cls="car", width=60.0, height=100.0) -> RangedObject:
    return RangedObject(
        track=Track(
            track_id=1,
            bbox=BBox(u - width / 2, 150, u + width / 2, 150 + height),
            class_id=2, class_name=cls, confidence=0.9,
        )
    )


# ------------------------------------------------------------------ matching


def test_a_report_at_the_right_place_matches():
    cam = camera()
    g = truth(x_m=2.0, z_m=15.0)
    r = report(project_column(g, cam))
    result = match_frame([g], [r], cam)
    assert len(result.matches) == 1
    assert result.missed == []
    assert result.matches[0].pixel_error < 1.0


def test_a_report_far_away_does_not_match():
    cam = camera()
    g = truth(x_m=0.0, z_m=15.0)
    r = report(project_column(g, cam) + 400)
    result = match_frame([g], [r], cam)
    assert result.matches == []
    assert len(result.missed) == 1


def test_class_must_agree():
    """A detected car must never satisfy a pedestrian label."""
    cam = camera()
    g = truth(cls="person")
    r = report(project_column(g, cam), cls="car")
    assert match_frame([g], [r], cam).matches == []


def test_each_report_satisfies_at_most_one_label():
    """Two labels must not both be scored as found by one detection."""
    cam = camera()
    a = truth(x_m=0.0, z_m=15.0)
    b = truth(x_m=0.1, z_m=15.0)
    r = report(project_column(a, cam))
    result = match_frame([a, b], [r], cam)
    assert len(result.matches) == 1
    assert len(result.missed) == 1


def test_tolerance_grows_with_apparent_size():
    """A near, wide object gets more slack than a far, narrow one.

    Fixed pixel tolerance would be wrong at one end or the other.
    """
    cam = camera()
    near = truth(z_m=5.0, width=1.8)
    far = truth(z_m=40.0, width=1.8)
    offset = 80.0
    near_hit = match_frame([near], [report(project_column(near, cam) + offset)], cam)
    far_hit = match_frame([far], [report(project_column(far, cam) + offset)], cam)
    assert len(near_hit.matches) == 1
    assert len(far_hit.matches) == 0


def test_a_distant_box_in_the_same_column_does_not_match():
    """A missed near car must stay missed, not be 'found' by a far car behind it.

    Drive 0015 (EXPERIMENTS.md M4): a car 9 m ahead was paired with a 16 px box
    of a car about 50 m away, and the far car's correct range scored as +500%.
    """
    cam = camera()
    g = truth(x_m=-4.0, z_m=9.0)  # projects to about 120 px tall
    far_box = report(project_column(g, cam), height=16.0)
    result = match_frame([g], [far_box], cam)
    assert result.matches == []
    assert len(result.missed) == 1


def test_the_right_sized_box_wins_over_a_closer_column():
    """Size is checked before the nearest column is chosen."""
    cam = camera()
    g = truth(x_m=0.0, z_m=10.0)  # projects to about 108 px tall
    u = project_column(g, cam)
    wrong = report(u, height=15.0)
    right = report(u + 20.0, height=110.0)
    result = match_frame([g], [wrong, right], cam)
    assert len(result.matches) == 1
    assert result.matches[0].reported is right


def test_a_label_without_height_skips_the_size_check():
    cam = camera()
    g = truth(z_m=15.0)
    g.height_m = 0.0
    result = match_frame([g], [report(project_column(g, cam), height=10.0)], cam)
    assert len(result.matches) == 1


def test_extra_reports_are_counted():
    cam = camera()
    g = truth()
    result = match_frame([g], [report(project_column(g, cam)), report(50), report(1000)], cam)
    assert len(result.matches) == 1
    assert result.n_extra == 2


def test_no_labels_means_every_report_is_extra():
    cam = camera()
    result = match_frame([], [report(300), report(600)], cam)
    assert result.matches == []
    assert result.n_extra == 2


def test_no_reports_means_everything_missed():
    cam = camera()
    result = match_frame([truth(), truth(x_m=3.0)], [], camera())
    assert len(result.missed) == 2
    assert result.n_extra == 0


# ------------------------------------------------------------------ same-kind pass (M5)


def test_a_cyclist_boxed_as_a_person_is_found_only_in_the_same_kind_pass():
    """A KITTI "Cyclist" is mapped to COCO bicycle; YOLO often boxes just the rider, as a person."""
    cam = camera()
    g = truth(cls="bicycle")
    r = report(project_column(g, cam), cls="person")
    first = match_frame([g], [r], cam)
    assert first.matches == []
    second = rematch_same_kind(first, [r], cam)
    assert len(second) == 1 and second[0].reported is r


def test_a_van_seen_as_a_truck_is_found_in_the_same_kind_pass():
    """A KITTI "Van" is mapped to COCO car; YOLO calls it a truck."""
    cam = camera()
    g = truth(cls="car")
    r = report(project_column(g, cam), cls="truck")
    assert len(rematch_same_kind(match_frame([g], [r], cam), [r], cam)) == 1


def test_a_different_kind_never_matches():
    """A car box must not satisfy a person label, and nothing matches a sign or light."""
    cam = camera()
    for label, seen in (("person", "car"), ("car", "person"), ("person", "traffic light")):
        g = truth(cls=label)
        r = report(project_column(g, cam), cls=seen)
        assert rematch_same_kind(match_frame([g], [r], cam), [r], cam) == []
    assert not same_kind("traffic light", "traffic light")  # no kind: exact pass only


def test_the_same_kind_pass_reuses_no_report_and_keeps_the_size_and_column_rules():
    cam = camera()
    car = truth(x_m=0.0, cls="car")
    cyclist = truth(x_m=4.0, cls="bicycle")
    r_car = report(project_column(car, cam), cls="car")
    r_far = report(project_column(cyclist, cam) + 400, cls="person")   # wrong column
    r_tiny = report(project_column(cyclist, cam), cls="person", height=10.0)  # wrong size
    reports = [r_car, r_far, r_tiny]
    first = match_frame([car, cyclist], reports, cam)
    assert [m.reported for m in first.matches] == [r_car]
    assert rematch_same_kind(first, reports, cam) == []
    # the exact match keeps its report: a second car label cannot take r_car in the second pass
    second_car = truth(x_m=0.0, z_m=15.0, cls="car")
    assert rematch_same_kind(match_frame([car, second_car], [r_car], cam), [r_car], cam) == []


# ------------------------------------------------------------------ filtering


def test_undetectable_classes_are_excluded():
    """KITTI's 'Misc' has no COCO equivalent.

    Scoring it against recall punishes the detector for not knowing a class
    that does not exist in its vocabulary. That understated the real recall.
    """
    kept = relevant_truths([truth(cls="misc"), truth(cls="car")])
    assert [g.coco_class for g in kept] == ["car"]


def test_far_lateral_objects_are_excluded():
    kept = relevant_truths([truth(x_m=30.0), truth(x_m=1.0)])
    assert len(kept) == 1


def test_truncated_objects_are_excluded():
    kept = relevant_truths([truth(trunc=0.9), truth(trunc=0.0)])
    assert len(kept) == 1


def test_objects_at_or_behind_the_camera_are_excluded():
    kept = relevant_truths([truth(z_m=0.5), truth(z_m=20.0)])
    assert len(kept) == 1


def test_occlusion_filter_is_opt_in():
    """Recall must count occluded objects; a fit must not use them."""
    objs = [truth(occ=1), truth(occ=0)]
    assert len(relevant_truths(objs)) == 2
    assert len(relevant_truths(objs, require_unoccluded=True)) == 1
