import sys
import os
import inspect
import csv
from pathlib import Path
from unittest.mock import patch
from datetime import datetime

root = Path(__file__).resolve().parents[1]
os.chdir(root)

assert len(sys.argv) == 2, \
    "Usage: python tools/test_adaptive_model.py MODEL"

model = Path(sys.argv[1]).resolve()
binary = root/"build/hardware_runner"

settings = root/(
    "hardware_inputs_v20_timing/"
    "hardware_sign_corrected.settings"
)

reference = root/(
    "offline_validation/compact_v20_v010_20261205_141838/"
    "references/C_open_racing_v020.csv"
)

baseline = root/(
    "hardware_runs/"
    "stage36d_C_open_racing_fixed_x2_20261215_200536"
)

out = root/"offline_validation"/(
    "model_pty_"+model.stem+"_"+
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

for p in (model,binary,settings,reference):
    assert p.is_file(), p

os.environ["HARDWARE_RUNNER"] = str(binary)
os.environ["STAGE31_OUT"] = str(out)

sys.path.insert(0,str(root/"tests"))

import test_tracking_pty as test

case = test.TrackingPTY(
    "test_stage31_open_racing_v020"
)

original = case.free_running
sig = inspect.signature(original)

def full_only(*args,**kwargs):
    b = sig.bind(*args,**kwargs)
    b.apply_defaults()

    if b.arguments.get("mode") != "full_adapt":
        return

    return original(*args,**kwargs)

case.free_running = full_only

original_popen = test.subprocess.Popen

def guarded_popen(args,*a,**kw):

    cmd = [str(x) for x in args]

    assert Path(cmd[0]).resolve() == binary
    assert "--tracking-pty-test" in cmd
    assert "--tracking-ground-rehearsal" in cmd
    assert "--tracking-ground-test" not in cmd
    assert "--drive" not in cmd
    assert cmd[cmd.index("--mode")+1] == "full_adapt"

    device = cmd[cmd.index("--device")+1]

    assert device.startswith("/dev/pts/")

    for key,path in [
        ("--model",model),
        ("--settings",settings),
        ("--reference",reference)
    ]:
        cmd[cmd.index(key)+1] = str(path)

    return original_popen(cmd,*a,**kw)

with patch.object(
    test.subprocess,"Popen",guarded_popen
):
    case.test_stage31_open_racing_v020()

p = out/"full_adapt"

s = dict(
    l.split("=",1)
    for l in (p/"summary.txt").read_text().splitlines()
)

assert s["mode"] == "full_adapt"
assert s["reason"] == "completed"
assert s["route_goal_reached"] == "1"
assert s["tracking_missed_slots"] == "0"
assert s["ground_test"] == "0"
assert s["ground_rehearsal"] == "1"
assert s["stop_ack"] == "1"
assert s["stationary_confirmed"] == "1"
assert s["active_invalid_tel"] == "0"

assert int(s["actor_updates"]) > 0
assert int(s["critic_updates"]) == int(
    s["tracking_transitions"]
)

assert (p/"initial.model").read_bytes() == \
    model.read_bytes()

assert (p/"reference.csv").read_bytes() == \
    reference.read_bytes()

assert (p/"effective_settings.txt").read_bytes() == \
    (baseline/"effective_settings.txt").read_bytes()

# Validate the new diagnostics against the actual Actor update batches.
import math
import subprocess
with (p/"tracking_control.csv").open(newline="") as f:
    control = list(csv.DictReader(f))
with (p/"tracking_transitions.csv").open(newline="") as f:
    transitions = list(csv.DictReader(f))
assert len(control) == len(transitions) == int(s["tracking_transitions"])
last_batch_end = 0
assigned = set()
for c, t in zip(control, transitions):
    assert c["planned_seq"] == t["command_seq"]
    assert c["enc_ms"] == t["enc_before_ms"]
    for prefix in ("actor_mu", "actor_sigma", "actor_latent"):
        assert all(math.isfinite(float(c[prefix+str(j)])) for j in range(8))
    assert all(float(c["actor_sigma"+str(j)]) > 0 for j in range(8))
    count = int(t["batch_size"])
    if count:
        first = int(t["actor_advantage_first_transition"])
        end = int(t["transition"])
        values = list(map(float,t["actor_advantages"].split(";")))
        assert first == last_batch_end+1
        assert len(values) == count and first+count-1 <= end
        assert all(math.isfinite(v) for v in values)
        ids = set(range(first,first+count))
        assert not assigned.intersection(ids)
        assigned.update(ids)
        last_batch_end = end
    else:
        assert not t["actor_advantage_first_transition"]
        assert not t["actor_advantages"]
assert assigned
print("Actor diagnostic logging: PASS")
subprocess.run([sys.executable, str(root/"tools/plot_learning_diagnostics.py"), str(p)], check=True)
for name in ("full_adapt_weights.png","actor_learning_diagnostics.png"):
    assert (p/name).stat().st_size > 0

print("\n===== MODEL VALIDATION =====")
print("Model:",model)
print("Transitions:",s["tracking_transitions"])
print("Actor updates:",s["actor_updates"])
print("Critic updates:",s["critic_updates"])
print("Progress:",s["full_route_progress_m"])
print("Max compute ms:",s["tracking_max_compute_ms"])
print("Missed slots:",s["tracking_missed_slots"])
print("Effective settings: IDENTICAL")
print("Output:",out)
print("MODEL PTY: PASS")
