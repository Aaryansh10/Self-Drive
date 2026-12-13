import math

import numpy as np
import pytest

from parking_detection.slot_core import Slot, SlotTracker


def detection(*, complete=True, x=0., yaw=0., width=3.):
    return Slot(np.array([x, 0.]), yaw, width, 4. if complete else 6.,
                .95 if complete else .45, back_seen=complete)


def test_partial_view_preserves_measured_geometry_but_ages_confirmation():
    tracker = SlotTracker()
    for _ in range(8):
        tracker.update([detection()])
    track = tracker.tracks[0]
    confidence = track.confidence
    for _ in range(4):
        tracker.update([detection(complete=False, x=.4, yaw=.2, width=3.2)])
    assert len(tracker.tracks) == 1
    assert track.slot.center == pytest.approx([0., 0.])
    assert track.slot.yaw == 0.
    assert track.slot.width == pytest.approx(3.)
    assert track.slot.depth == 4.
    assert track.slot.score == .95
    assert track.confidence < confidence
    tracker.update([detection()])
    assert track.misses == 0
    assert track.confidence == pytest.approx(confidence)


@pytest.mark.parametrize('other', [detection(yaw=math.pi), detection(width=6.)])
def test_opposite_mouth_or_different_width_cannot_corrupt_track(other):
    tracker = SlotTracker()
    tracker.update([detection()])
    tracker.update([other])
    assert len(tracker.tracks) == 2
    assert tracker.tracks[0].slot.yaw == 0.
    assert tracker.tracks[0].slot.width == 3.


def test_partial_track_can_still_become_complete():
    tracker = SlotTracker()
    tracker.update([detection(complete=False)])
    identity = tracker.tracks[0].id
    tracker.update([detection(x=.2)])
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].id == identity
    assert tracker.tracks[0].slot.back_seen
    assert tracker.tracks[0].slot.depth == 4.
    assert tracker.tracks[0].slot.center == pytest.approx([.2, 0.])
