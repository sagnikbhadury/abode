"""Fast likelihood tables against the slow reference: every shortcut off and 64,000 importance draws per grid point. Labels are simulated on real square layouts."""
import sys, time; sys.dont_write_bytecode = True; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tables as T, numpy as np, cohort_design_study as cd, ep_table as ept, label_field as lf
r = np.random.default_rng(5); tot = {}
for nm in ("panc", "crc"):
    tm = dict(geo=0., fast=0.); dif, rel, gaps, meth, post = [], [], [], [], []
    for im in cd.cohort(nm)[3][2::int(sys.argv[1])]:
        f = r.choice([.0, .6, 1.2, 3.]) * im["CH"] @ r.standard_normal(len(im["CH"])); a = r.random(im["n"]) < 1 / (1 + np.exp(-f[im["h"]] - r.normal())); n = np.bincount(im["q"]).astype(float); y = np.bincount(im["q"], weights=a).astype(float)
        t = time.time(); geo = T.Geo(im["xy"]); tm["geo"] += time.time() - t; t = time.time(); o, gap, conv = T.table(y, n, geo, r); tm["fast"] += time.time() - t; assert conv
        eta = lf.laplace(y, n, geo.K)[1]; m1, S1 = ept.ep(y, n, geo.K, eta)[:2]; m2, S2, _ = T.ep(y, n, geo.K, eta); assert np.abs(m1 - m2).max() < .02, np.abs(m1 - m2).max()
        ref = np.array([ept.summ(np.concatenate([T.isamp(y, n, geo, g, m1[g], np.linalg.cholesky(S1[g] + 1e-9 * np.eye(len(y))), 8000, r) for _ in range(8)])) for g in range(28)])
        d = o[:, 0] - ref[:, 0]; near = ref[:, 0] > ref[:, 0].max() - 15; dif.append(np.where(near, d, np.nan)); meth.append(o[:, 3]); gaps.append(gap)
        p, q = (np.exp(v - v.max()) for v in (o[:, 0], ref[:, 0])); post.append(np.abs(p / p.sum() - q / q.sum()).sum() / 2)
    dif, meth = np.array(dif), np.array(meth); k = len(dif)
    print(nm, "images", k, "| s/image geometry %.2f table %.2f" % (tm["geo"] / k, tm["fast"] / k), "| near grid points: rms error %.3f, largest %.2f, mean %.4f" % (np.sqrt(np.nanmean(dif ** 2)), np.nanmax(np.abs(dif)), np.nanmean(dif)),
          "| SMC %.3f not refined %.3f" % ((np.isin(meth, (1, 2))).mean(), (meth == 3).mean()), "| total variation of grid posterior: median %.4f max %.4f" % (np.median(post), max(post)), "| largest SMC gap %.2f" % max(gaps), flush=True)
