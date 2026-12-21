import pandas as pd
from pathlib import Path; D = str(Path(__file__).resolve().parents[2])
c = pd.read_csv(D + "/revision_outputs/sdsi/field_panc_checks.csv"); b = pd.read_csv(D + "/revision_outputs/sdsi/field_bayes.csv")
f = lambda v: f"${v:.3f}$".replace("$-", "$-") if v < 0 else f"{v:.3f}"
rows = [("Main analysis (squares of side 100)", b[(b.analysis == "panc main")]),
        ("Squares of side 50", c[c.check == "squares of side 50"]), ("Squares of side 150", c[c.check == "squares of side 150"]), ("Squares of side 200", c[c.check == "squares of side 200"]),
        ("Shared abundance range (56 images)", c[c.check.str.startswith("shared abundance")]),
        ("SMC grid points shifted by $-0.5$", c[c.check == "SMC grid points shifted by -0.5"]), ("SMC grid points shifted by $+0.5$", c[c.check == "SMC grid points shifted by +0.5"]),
        ("Interaction prior SD 0.25", b[b.analysis == "panc interaction prior SD 0.25"])]
L = [r"\begin{table}[ht]\centering\footnotesize\setlength{\tabcolsep}{4pt}", r"\caption{Checks of the regional separation in the pancreas (PDAC minus IPMN): estimate and 95\% credible interval, and posterior probability of the sign of the organization difference. Square sides in pixels.}\label{tab:panccheck}",
     r"\begin{tabular}{lccc}", r"\toprule", r"Analysis & Total & Organization & $P$(sign) \\", r"\midrule"]
for nm, d in rows:
    t = d[d.quantity == "D_total"].iloc[0]; o = d[d.quantity == "D_org"].iloc[0]
    L.append(f"{nm} & {f(t['mean'])} ({f(t.lo)}, {f(t.hi)}) & {f(o['mean'])} ({f(o.lo)}, {f(o.hi)}) & {o.pd:.3f} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(D + "/manuscript/sdsi/supplement/tab_panccheck.tex", "w", encoding="utf8").write("\n".join(L) + "\n"); print("\n".join(L))
