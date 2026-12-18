"""Non-sensitive synthetic inputs for cross-language numerical validation."""

import csv
import math
from pathlib import Path


def synthetic_rows():
    rows = []
    for i in range(1, 129):
        z = math.sin(i * 0.31) + (i % 7) / 5
        error = math.cos(i * 0.43) + (i % 3) / 10
        x = 0.8 * z + 0.6 * error + math.sin(i * 0.17)
        y = 1.2 + 0.65 * x + 0.4 * error + math.cos(i * 0.27)
        rows.append({"id": i, "cluster": (i - 1) // 4 + 1, "x": x, "z": z, "y": y,
                     "w": 0.3 + (i % 11) / 7, "age_son1": 25 + (i * 7) % 31,
                     "age_pop1": 25 + (i * 11) % 31})
    return rows


def write_stata_check(directory):
    """Write only invented observations; no Census records leave the server."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "synthetic.csv").open("w", newline="") as stream:
        rows = synthetic_rows()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    program = '''version 17
clear all
set more off
capture log close
log using "oracle.log", text replace
import delimited "synthetic.csv", clear asdouble
reg y x [aw=w], vce(cluster cluster)
lincom x
display "CHECK OLS " %21.15g r(estimate) " " %21.15g r(se) " " %21.15g r(lb) " " %21.15g r(ub)
ivregress 2sls y (x=z) [aw=w], vce(cluster cluster)
lincom x
display "CHECK IV " %21.15g r(estimate) " " %21.15g r(se) " " %21.15g r(lb) " " %21.15g r(ub)
foreach role in son1 pop1 {
    forvalues power=1/4 {
        generate double a_`role'_`power'=(age_`role'-40)^`power'
    }
}
reg y a_son1_1-a_pop1_4 [aw=w]
predict double age_residual, residuals
export delimited id age_residual using "age_residuals.csv", replace
display "CHECK COMPLETE"
log close
exit, clear
'''
    (directory / "numerical_check.do").write_text(program, encoding="ascii")
