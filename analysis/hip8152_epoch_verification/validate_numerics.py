"""Numerically verify the exposure integration against dense exact evaluation."""

import json
import numpy as np
import batman
from fit_epoch import TransitFit, OUT

f = TransitFit()
best = f.optimize().x
rng = np.random.default_rng(8152)
tests = [best] + [
    np.array(
        [
            rng.uniform(-0.025, 0.025),
            rng.uniform(-0.5, 0.5),
            rng.uniform(0.01, 0.018),
            rng.uniform(0.01, 0.95),
            rng.uniform(0.09, 0.17),
        ]
    )
    for _ in range(20)
]
errors = []
for th in tests:
    approx = f.transit(th)
    f.params.t0 = th[0]
    direct = batman.TransitModel(
        f.params, f.tr, supersample_factor=301, exp_time=120 / 86400
    ).light_curve(f.params)
    errors.append(
        dict(
            max_ppm=float(np.max(np.abs(approx - direct)) * 1e6),
            rms_ppm=float(np.sqrt(np.mean((approx - direct) ** 2)) * 1e6),
        )
    )
report = dict(
    template_step_seconds=float(np.diff(f.grid)[0] * 86400),
    reference_supersampling=301,
    n_tests=len(tests),
    errors=errors,
)
assert max(x['max_ppm'] for x in errors) < 0.5, report
(OUT / 'numerical_validation.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
