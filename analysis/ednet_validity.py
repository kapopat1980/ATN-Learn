import csv, glob, sys, json, numpy as np
KT, QF = sys.argv[1], sys.argv[2]
ans, part = {}, {}
for r in csv.DictReader(open(QF)): ans[r["question_id"]] = r["correct_answer"]; part[r["question_id"]] = r["part"]
users = []
for fn in sorted(glob.glob(KT + "/*.csv")):
    rows = [(int(r["timestamp"]), r["question_id"], r["user_answer"] == ans.get(r["question_id"], "?"), float(r["elapsed_time"]) / 1000.0)
            for r in csv.DictReader(open(fn)) if r["question_id"] in ans]
    rows.sort()
    if len(rows) >= 30: users.append(rows)
print("users>=30 interactions:", len(users), "interactions:", sum(map(len, users)))
cnt, hit, el = {}, {}, {}
for u in users:
    for t, q, c, e in u: cnt[q] = cnt.get(q, 0) + 1; hit[q] = hit.get(q, 0) + c; el.setdefault(q, []).append(e)
ok = {q for q in cnt if cnt[q] >= 20}
p = {q: min(max(hit[q] / cnt[q], .02), .98) for q in ok}; h = {q: -np.log(p[q] / (1 - p[q])) for q in ok}
med = {q: float(np.median(el[q])) for q in ok}
X, Y, Yn, DROP, UID = [], [], [], [], []
for ui, u in enumerate(users):
    for j in range(1, len(u) - 1):
        t, q, c, e = u[j]; tp, qp, cp, ep = u[j - 1]; tn = u[j + 1][0]
        if q not in ok: continue
        rapid = float(e < .45 * med[q]); z = np.log(max(e, .5) / med[q]) / 0.7
        brk = float((t - tp) / 1000.0 - ep > 300)
        a = ((1 - rapid) + np.exp(-z * z / 2) + (1 - brk)) / 3
        X.append((h[q], a, rapid, brk, abs(z))); Y.append(c); Yn.append(u[j + 1][2]); DROP.append(float((tn - t) / 1000.0 > 1800)); UID.append(ui)
X = np.array(X); Y = np.array(Y, float); Yn = np.array(Yn, float); DROP = np.array(DROP); UID = np.array(UID)
def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def fit(F, y, it=300, lr=.5):
    F = np.c_[np.ones(len(F)), (F - F.mean(0)) / F.std(0)]; w = np.zeros(F.shape[1])
    for _ in range(it): pr = 1 / (1 + np.exp(-F @ w)); w -= lr * F.T @ (pr - y) / len(y)
    return F @ w, w
res = {}
for name, y in (("current_correct", Y), ("next_correct", Yn), ("session_end_30min", DROP)):
    s0, _ = fit(X[:, [0]], y); s1, w1 = fit(X[:, [0, 1]], y); s2, w2 = fit(X[:, [0, 2, 3, 4]], y)
    sa, wa = fit(X[:, [1]], y)
    res[name] = dict(auc_difficulty_only=auc(s0, y), auc_difficulty_plus_proxy=auc(s1, y), auc_proxy_only=auc(sa, y),
                     auc_difficulty_plus_components=auc(s2, y), proxy_coef_std=float(w1[2]), base_rate=float(y.mean()))
    # user-level bootstrap CI of auc gain
    rng = np.random.default_rng(0); g = []
    ids = np.unique(UID)
    for _ in range(100):
        pick = rng.choice(ids, len(ids)); m = np.isin(UID, pick)
        g.append(auc(s1[m], y[m]) - auc(s0[m], y[m]))
    res[name]["auc_gain_proxy_ci95"] = [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]
print(json.dumps(res, indent=1))
# zone check: observational
bins = {}
for u in users:
    hist = {}
    for j, (t, q, c, e) in enumerate(u):
        if q not in ok: continue
        pt = part[q]; hs = hist.setdefault(pt, [])
        if len(hs) >= 5:
            m = np.clip(np.mean(hs[-10:]), .05, .95); d = h[q] + np.log(m / (1 - m)) * 1.0  # item difficulty minus -logit(mastery) => h - logit-neg
            d = h[q] - (-np.log(m / (1 - m)))   # >0 harder than learner's level
            fut = [x[2] for x in u[j + 1: j + 60] if x[1] in ok and part[x[1]] == pt][:5]
            if len(fut) == 5:
                gain = float(np.mean(fut) - np.mean(hs[-5:]))
                b = int(np.digitize(d, [-2, -1, -.5, .5, 1, 2])); bins.setdefault(b, []).append(gain)
        hs.append(c)
names = ["<-2 (much easier)", "-2..-1", "-1..-.5", "-.5..+.5 (matched)", ".5..1", "1..2", ">2 (much harder)"]
print("\nobservational change in next-5 correct rate vs previous-5, by item difficulty minus learner level")
for b in sorted(bins):
    a = np.array(bins[b]); print(f"{names[b]:22s} n={len(a):7d} mean_gain={a.mean():+.3f} se={a.std()/np.sqrt(len(a)):.3f}")
