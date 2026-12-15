#!/usr/bin/env python3

import sys
from itertools import product
import calibrate_stage32 as cal

names = ["V20", "S025", "C2500"]

for i, (actor_lr, critic_lr, sigma) in enumerate(
    product(
        [0.0001, 0.00025],
        [2500, 5000, 10000],
        [0.025, 0.05]
    ),
    start=1
):
    name = "V21" if i == 10 else f"H{i:02d}"

    cal.CANDIDATES[name] = (
        actor_lr,
        critic_lr,
        cal.GAMMA,
        sigma
    )

    names.append(name)

if "--candidates" not in sys.argv:
    sys.argv.extend(["--candidates", *names])

print("Stage32 combined configurations:")
for name in names:
    print(name, cal.CANDIDATES[name])

raise SystemExit(cal.main())
