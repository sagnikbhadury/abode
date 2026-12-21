"""Supplementary table of the calibration with the regional separation, from the scored files (written 19 Dec 2026)."""
import re
from pathlib import Path
O = Path(__file__).resolve().parents[2] / "revision_outputs/sdsi"; T = Path(__file__).resolve().parents[2] / "manuscript/sdsi/supplement/tab_calfield.tex"
def read(f, co):
    s = open(O / f).read(); s = s[s.index(f"== {co} =="):]; s = s[:s.index("RESULT")]; r = {}
    for m in re.finditer(r"^(\S+)\s+([\d.]+)\s+(\d+)\s+(TRUE|FALSE)", s, re.M): r[m.group(1)] = (float(m.group(2)), int(m.group(3)))
    return r
C = [read("field_calibration.txt", "panc"), read("field_calibration.txt", "crc"), read("field_calibration_hcc.txt", "hcc")]
N = [("b[1]", r"$\alpha$"), ("b[2]", r"$\delta$"), ("b[3]", r"$\beta_1$"), ("b[4]", r"$\beta_2$"), ("b[5]", r"$\beta_3$"), ("b[6]", r"$\theta_1$"), ("b[7]", r"$\theta_2$"),
     ("omega", r"$\omega$"), ("r", r"$r$"), ("w[1]", r"$w_1$"), ("w[2]", r"$w_2$"), ("D_org_fix", r"$\Delta_{\mathrm{org}}$")]
f = lambda p: f"{p:.3f}" if p < .01 else f"{p:.2f}"
L = [r"\begin{table}[h]", r"\centering", r"\caption{Calibration with the regional separation, 200 datasets per cohort: $p$-value for uniform ranks, and number of 90\% credible intervals that contain the true value. $\Delta_{\mathrm{org}}$ is computed with fixed image weights. Squares of side 100 pixels in the pancreas and CRC, and 200 units in HCC.}\label{tab:calfield}",
     r"\small", r"\begin{tabular}{lrrrrrr}", r"\toprule", r" & \multicolumn{2}{c}{Pancreas (75 images)} & \multicolumn{2}{c}{CRC (85 images)} & \multicolumn{2}{c}{HCC (237 images)} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}", r"Parameter & $p$ & Intervals & $p$ & Intervals & $p$ & Intervals \\", r"\midrule"]
for k, nm in N: L.append(nm + " & " + " & ".join(f"{f(c[k][0])} & {c[k][1]}" for c in C) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]; T.write_text("\n".join(L) + "\n", encoding="utf8"); print("\n".join(L))
