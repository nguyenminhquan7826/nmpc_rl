"""Offline config isolation and safe model update; never writes live models."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from controller_config import CONFIG, MODES, PROFILES, mode_config
from restore_v11 import all_models, apply_models, contract, check_contract

baseline = all_models()
assert len(baseline) == 8
# Changing one mode must not affect another mode or historical LR50.
c = CONFIG["V11"]["actor_adapt"]
old = c["gamma"]
try:
    c["gamma"] = .95 if old != .95 else .93
    modified = all_models()
    assert [k for k in baseline if baseline[k] != modified[k]] == ["V11_actor_adapt.model"]
    c["gamma"] = 1.01
    try:
        all_models()
    except ValueError:
        pass
    else:
        raise AssertionError("accepted invalid gamma")
finally:
    c["gamma"] = old

# Deep copies: no aliasing between modes/shared config.
a = mode_config("V11", "fixed")
b = mode_config("V11", "critic_adapt")
orig = b["fixed_q"][0]
a["fixed_q"][0] = -1
assert mode_config("V11", "critic_adapt")["fixed_q"][0] == orig
assert baseline == all_models()
# Apply to temporary model store, never repository files.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)/"models"
    build = Path(tmp)/"build"
    header = root.parent/"include/v11_config.generated.hpp"
    header.parent.mkdir()
    header.write_text(contract(baseline))
    root.mkdir()
    build.mkdir()
    for name, data in baseline.items():
        (root/name).write_text(data)
    marks = [build/m for m in ("hse2_pty.sha256", "hse2_hardware_pty.sha256")]
    marks.extend(build/f"hse2_x2_{mode}_pty.sha256" for mode in MODES)
    marks.extend(build/f"hse2_1155a_{mode}_pty.sha256" for mode in MODES)
    for m in marks:
        m.write_text("marker")
    apply_models(root, baseline, build)
    assert all(m.is_file() for m in marks)
    apply_models(root, modified, build)
    check_contract(root, modified)
    assert contract(baseline) != contract(modified)
    assert all(not m.exists() for m in marks)
    assert all((root/k).read_text() == v for k, v in modified.items())
    backups = list((root.parent/"model_backups").iterdir())
    assert len(backups) == 1
    assert all((backups[0]/k).read_text() == v for k, v in baseline.items())
print("PASS centralized config: per-mode isolation, gamma validation, backup and PTY invalidation")

fixed = CONFIG["V11"]["fixed"]
saved = fixed.copy()
try:
    fixed.update(fixed_qf=[120, 30, 500, 20, 100, 100], gamma=.95,
                 critic_p="fixed_qf", critic_lower=[60, 15, 150, 10, 50, 50],
                 critic_upper=[360, 90, 750, 180, 19293.75, 20212.5])
    candidate = all_models()
    assert all(candidate[k] == baseline[k] for k in baseline if k != "V11_fixed.model")
    assert "critic_p 6 120 30 500 20 100 100" in candidate["V11_fixed.model"]
    fixed["fixed_q"] = list(mode_config("V11", "fixed")["fixed_q"])
    fixed["fixed_q"][2] = mode_config("V11", "fixed")["upper"][2]
    try:
        all_models()
    except ValueError as error:
        assert "V11/fixed: fixed_q[2] (yaw)" in str(error)
    else:
        raise AssertionError("accepted Q at upper bound")
finally:
    fixed.clear()
    fixed.update(saved)
assert baseline == all_models()
print("PASS Fixed custom Qf, gamma, strict Q bounds and mode isolation")
