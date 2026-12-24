"""Run from deployment_cpp14 after compiling tests/v11_probe.cpp as ./probe."""
import io
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path("../nmpc_casadi").resolve()))
from gaussian_weight_actor import GaussianWeightActor

with np.load("results_v11_best/checkpoint_best_frozen.npz", allow_pickle=False) as z:
    m = json.loads(z["metadata"].item())
    actor = GaussianWeightActor(np.random.default_rng(0),
        *(np.array(m[k]) for k in ("initial_Q","initial_R","Q_lower","Q_upper","R_lower","R_upper")),
        sigma_lower=m["sigma_lower"],sigma_upper=m["sigma_upper"],sigma_initial=m["sigma_initial"])
    for name in actor.params:
        actor.params[name] = z["actor_"+name].copy()
    p = z["critic_physical_P"]

for profile in ("V11", "V11_LR50"):
    for i, mode in enumerate(("fixed","actor_adapt","critic_adapt","full_adapt")):
        model = f"models/{profile}_{mode}.model"
        data = subprocess.check_output(["./probe",model,str(i)],text=True)
        actual = np.loadtxt(io.StringIO(data))
        expected = []
        for j in range(32):
            a = actor.propose(np.sin(j+np.arange(17)*.3),deterministic=True)
            q,r = m["initial_Q"],m["initial_R"]
            if i in (1,3):
                q,r = actor.physical_diagonals(a.mu+a.sigma*np.cos(j-np.arange(8)*.2))
            terminal = p if i >= 2 else m["initial_P"]
            if profile == "V11" and mode == "fixed":
                terminal = [120, 30, 500, 60, 130, 130]
            expected.append(np.r_[a.mu,a.sigma,q,r,terminal])
        np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)
        print(model, "max absolute error",np.max(np.abs(actual-expected)))
