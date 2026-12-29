import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from campaign_v1154 import evaluate, CASES
assert len(CASES) == len(set(CASES)) == 16
meta = dict.fromkeys(("stop_ack", "stationary_confirmed", "hse2_hardware",
                      "hse2_control", "hse2_valid", "hse2_clock_screen",
                      "ground_test", "goal_checked", "goal_controller_reached",
                      "goal_requires_hse", "route_goal_reached"), "1")
meta.update(dict.fromkeys(("ground_rehearsal", "tracking_missed_slots", "active_invalid_tel"),"0"))
meta.update(state_estimator="hse2", reason="completed")
for source in ("guard", "hse"):
    for metric in ("progress", "cte", "distance"):
        meta[f"goal_{source}_{metric}_ok"]="1"
audit=dict.fromkeys(("replay_match", "covariance_positive_definite", "nis_consistent"),True)
assert evaluate(meta,audit)["strict_pass"]
for key,val in (("goal_guard_progress_ok","0"),("goal_guard_cte_ok","0"),
                ("goal_hse_cte_ok","0"),("stop_ack","0"),("goal_checked","0")):
    test=dict(meta, **{key:val})
    assert not evaluate(test,audit)["strict_pass"]
assert not evaluate(meta,{})["strict_pass"]
assert not evaluate(dict(meta,reason="full_route_goal_not_verified"),audit)["strict_pass"]
print("PASS campaign: 16 unique cases; strict PASS requires terminal and STOP evidence")
