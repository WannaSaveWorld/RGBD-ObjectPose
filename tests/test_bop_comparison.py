from objectpose.compare_bop import evaluate_distances, target_key
from objectpose.replay_fallback import replay


def target(frame, **kwargs):
    return {"scene_id": 2, "im_id": frame, "obj_id": 1, "poses": {}, **kwargs}


def test_missing_target_remains_in_mssd_denominator():
    first, second = target(1), target(2)
    summary = evaluate_distances([first, second], {target_key(first): 10.0}, {1: 100.0})
    assert summary["returned"] == 1
    assert summary["mssd_at_0.10d_successes"] == 1
    assert summary["mssd_at_0.10d_recall"] == 0.5


def test_fallback_rescues_only_a_missing_accepted_pose():
    first, second = target(1), target(2)
    primary_rows = [{**first, "poses": {"reranked_gated": "primary"}}, second]
    backup_rows = [{**row, "poses": {"reranked_gated": "backup"}} for row in (first, second)]
    identity = {"target_manifest_sha256": "same", "registration_method": "same"}
    rows = replay({**identity, "frames": primary_rows}, {**identity, "frames": backup_rows})
    assert [row["poses"]["reranked_gated"] for row in rows] == ["primary", "backup"]
    assert [row["source"] for row in rows] == ["primary", "yolo_fallback"]
