"""BiSPM WP0.5 v0.3: staged, prospectively frozen G2 evaluation."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
CLASSES = ("M1", "M2", "M3", "M3b", "M4", "M5", "M6")
LTD_MODELS = ("M3", "M3b", "M4")
SIGNATURE = ("suppression", "savings", "activity")
STANDARD = ("pB", "pC", "pO")
REPEATED = tuple(f"{r}_{k}" for k in ("none", "similar", "dissimilar") for r in ("pB", "pC", "pO"))
BEHAVIORAL_MEANS = STANDARD + ("pBsup", "suppression", "naive_trials", "relearn_trials", "savings") + REPEATED
BEHAVIORAL_WHITELIST = BEHAVIORAL_MEANS + tuple(name + "_sd" for name in BEHAVIORAL_MEANS)
LATENT_FIELDS = ("ltd_occupancy", "net_ab_change", "degenerate")
HASHED = (
    "BiSPM_WP0_5_Quantitative_Specification_and_G2_Gate_v0_3.docx",
    "BiSPM_WP0_5_v0_3_Provenance_and_Amendment_Record.docx",
    "BiSPM_WP0_5_v0_2_Invalid_Run_Disposition.docx",
    "wp05_config_v03.json", "wp05_g2_v03.py", "test_wp05_v03.py",
    "run_wp05_v03.sh", "requirements_wp05_v03.txt",
)

def load_config(path=ROOT / "wp05_config_v03.json"):
    return json.loads(Path(path).read_text())

def draw(rng, bounds):
    return float(rng.uniform(*bounds))

def sample_params(rng, c):
    td, tp = draw(rng, c["theta_d"]), draw(rng, c["theta_p"])
    while tp - td < .20:
        tp = draw(rng, c["theta_p"])
    return dict(td=td, tp=tp, ed=draw(rng, c["eta_d"]), ep=draw(rng, c["eta_p"]),
                sig=draw(rng, c["activation_sigma"]), rho=draw(rng, c["rho"]),
                decay=draw(rng, c["decay"]), cap=draw(rng, c["capacity"]),
                phi=draw(rng, c["context_drift"]), pbg=draw(rng, c["background_probability"]))

def plastic(w, post, x, p, has_ltd):
    if post >= p["tp"]:
        return float(np.clip(w + p["ep"] * x * (1 - w), 0, 1))
    if has_ltd and post >= p["td"]:
        return float(np.clip(w - p["ed"] * x * w, 0, 1))
    return float(w)

def readout(wb, wc, c, rng=None, context_b=1.0, context_c=1.0, suppress=False, noisy=True):
    noise_b = rng.normal(0, c["readout_noise_sigma"]) if noisy and rng is not None else 0.0
    noise_c = rng.normal(0, c["readout_noise_sigma"]) if noisy and rng is not None else 0.0
    b = c["readout_gain"] * context_b * wb + noise_b
    cc = -1e6 if suppress else c["readout_gain"] * context_c * wc + noise_c
    z = np.array([b, cc, c["omission_logit"]], dtype=float)
    z -= z.max()
    q = np.exp(z); q /= q.sum()
    q = (1 - c["lapse_rate"]) * q + c["lapse_rate"] / 3
    return q

def terminal_weight_no_decay(c):
    w = .05
    for _ in range(c["trials_ab"]):
        w = w + c["eta_p"][0] * (1 - w)
    return w

def terminal_weight_with_decay(c):
    w = .05
    for _ in range(c["trials_ab"]):
        w = (w + c["eta_p"][0] * (1 - w)) * (1 - c["decay"][1])
    return w

def reachability(c, weight):
    return float(readout(weight, .05, c, noisy=False)[0])

def train_trial(model, wb, wc, target, p, c, rng, trace=None):
    has_ltd = model in LTD_MODELS
    if target == "B":
        wb = plastic(wb, 1.0, 1.0, p, has_ltd)
    else:
        wc = plastic(wc, 1.0, 1.0, p, has_ltd)
        old = float(np.clip(p["rho"] * wb + rng.normal(0, p["sig"]), 0, 1))
        before = wb
        wb = plastic(wb, old, 1.0, p, has_ltd)
        if trace is not None:
            trace.append((old, before, wb))
    if model in ("M2", "M4"):
        wb *= 1 - p["decay"]; wc *= 1 - p["decay"]
    if model == "M5" and wb + wc > p["cap"]:
        scale = p["cap"] / (wb + wc); wb *= scale; wc *= scale
    return float(wb), float(wc)

def context_after_ac(model, context, p):
    return context * (1 - p["phi"]) if model == "M6" else context

def isolated_terminal(model, target, p, c, rng):
    wb = wc = .05; context = 1.0
    n = c["trials_ab"] if target == "B" else c["trials_ac"]
    for _ in range(n):
        wb, wc = train_trial(model, wb, wc, target, p, c, rng)
        if target == "C": context = context_after_ac(model, context, p)
    q = readout(wb, wc, c, noisy=False)
    return float(q[0 if target == "B" else 1])

def trials_to_criterion(model, wb, wc, target, context_b, p, c, rng):
    index = 0 if target == "B" else 1
    for t in range(1, c["relearning_cap"] + 1):
        wb, wc = train_trial(model, wb, wc, target, p, c, rng)
        # A newly instructed target is encoded in the current context; its match is 1.
        if readout(wb, wc, c, context_b=1.0 if target == "B" else context_b,
                   context_c=1.0, noisy=False)[index] >= c["criterion"]:
            return t, False
    return c["relearning_cap"], True

def ltd_feasibility(model, p, c, rng):
    """Permitted pre-run synaptic diagnostic; produces no response outcome."""
    wb = wc = .05; trace = []
    for _ in range(c["trials_ab"]):
        wb, wc = train_trial(model, wb, wc, "B", p, c, rng)
    before = wb
    for _ in range(c["trials_ac"]):
        wb, wc = train_trial(model, wb, wc, "C", p, c, rng, trace)
    occupancy = sum(p["td"] <= a < p["tp"] for a, _, _ in trace) / max(1, len(trace))
    change = wb - before
    degenerate = occupancy < c["m3_ltd_occupancy_min"] or change >= 0
    return float(occupancy), float(change), bool(degenerate)

def activity_tick(model, wb, wc, p, c, rng, kind):
    if model in ("M2", "M4"):
        wb *= 1 - p["decay"]; wc *= 1 - p["decay"]
    x = {"none": 0.0, "similar": c["similar_overlap"], "dissimilar": c["dissimilar_overlap"]}[kind]
    if model in LTD_MODELS and x > 0:
        post = float(np.clip(x * p["rho"] * wb + rng.normal(0, p["sig"]), 0, 1))
        wb = plastic(wb, post, x, p, True)
    if model == "M3b" and rng.random() < p["pbg"]:
        xbg = c["background_input"]
        post = float(np.clip(xbg * p["rho"] * wb + rng.normal(0, p["sig"]), 0, 1))
        wb = plastic(wb, post, xbg, p, True)
    return float(wb), float(wc)

def jitter_params(p, c, rng):
    out = p.copy(); cv = c["participant_jitter_cv"]
    for k in ("ed", "ep", "sig", "rho", "decay", "cap", "phi", "pbg"):
        out[k] = max(1e-8, p[k] * math.exp(rng.normal(-.5 * cv * cv, cv)))
    out["td"] = float(np.clip(p["td"] + rng.normal(0, .02), 0.05, .70))
    out["tp"] = float(np.clip(p["tp"] + rng.normal(0, .02), out["td"] + .20, .95))
    return out

def participant(model, p, c, rng, heterogeneity=False):
    p = jitter_params(p, c, rng) if heterogeneity else p
    wb = wc = .05; context = 1.0; trace = []
    for _ in range(c["trials_ab"]):
        wb, wc = train_trial(model, wb, wc, "B", p, c, rng)
    base_ab = float(readout(wb, .05, c, rng, noisy=True)[0])
    naive_trials, naive_censored = trials_to_criterion(model, .05, .05, "B", 1.0, p, c, rng)
    for _ in range(c["trials_ac"]):
        wb, wc = train_trial(model, wb, wc, "C", p, c, rng, trace)
        context = context_after_ac(model, context, p)
    post_wb = wb
    standard = readout(wb, wc, c, rng, context_b=context, context_c=1.0, noisy=True)
    suppressed = readout(wb, wc, c, rng, context_b=context, context_c=1.0, suppress=True, noisy=True)
    relearn_trials, relearn_censored = trials_to_criterion(model, wb, wc, "B", context, p, c, rng)
    savings = (naive_trials - relearn_trials) / max(1, naive_trials)
    values = {}
    for kind in ("none", "similar", "dissimilar"):
        b, cc, ct_b, ct_c = wb, wc, context, 1.0
        for _ in range(c["activity_events"]):
            b, cc = activity_tick(model, b, cc, p, c, rng, kind)
            if model == "M6":
                if kind == "similar": ct_b *= 1 - p["phi"]
                elif kind == "dissimilar":
                    ct_b *= 1 - .1 * p["phi"]; ct_c *= 1 - .1 * p["phi"]
        values[kind] = readout(b, cc, c, rng, context_b=ct_b, context_c=ct_c, noisy=True)
    if model in LTD_MODELS and trace:
        ltd_occ = sum(p["td"] <= a < p["tp"] for a, _, _ in trace) / len(trace)
        net_change = post_wb - trace[0][1]
    else:
        ltd_occ = np.nan; net_change = np.nan
    out = dict(pB=standard[0], pC=standard[1], pO=standard[2], pBsup=suppressed[0],
               suppression=suppressed[0] - standard[0], naive_trials=naive_trials,
               relearn_trials=relearn_trials, naive_censored=float(naive_censored),
               relearn_censored=float(relearn_censored), savings=savings, base_ab=base_ab,
               ltd_occupancy=ltd_occ, net_ab_change=net_change)
    for kind, q in values.items():
        out.update({f"pB_{kind}": q[0], f"pC_{kind}": q[1], f"pO_{kind}": q[2]})
    out["activity"] = out["pB_similar"] - out["pB_dissimilar"]
    return out

def aggregate(rows):
    out = {}
    for key in rows[0]:
        a = np.asarray([r[key] for r in rows], dtype=float)
        out[key] = float(np.nanmean(a)) if not np.isnan(a).all() else np.nan
        if key in BEHAVIORAL_MEANS:
            out[key + "_sd"] = float(np.nanstd(a, ddof=1))
    return out

def stage_a(c, smoke=False, output=ROOT / "stage_a_results_v03.json"):
    rng = np.random.default_rng(c["seed"])
    nvec = 10 if smoke else c["vectors_per_class"]
    rows = []; feasibility = []
    for model in CLASSES:
        for vector in range(nvec):
            p = sample_params(rng, c)
            ab = isolated_terminal(model, "B", p, c, rng)
            ac = isolated_terminal(model, "C", p, c, rng)
            nt, cens = trials_to_criterion(model, .05, .05, "B", 1.0, p, c, rng)
            rows.append(dict(model=model, vector=vector, ab=ab, ac=ac, naive_trials=nt, censored=float(cens)))
            if model in LTD_MODELS:
                occ, change, deg = ltd_feasibility(model, p, c, rng)
                feasibility.append(dict(model=model, vector=vector, ltd_occupancy=occ,
                                        net_ab_change=change, ltd_degenerate=float(deg)))
    df = pd.DataFrame(rows)
    means = df.groupby("model")[["ab", "ac", "censored"]].mean()
    w_no = terminal_weight_no_decay(c); w_decay = terminal_weight_with_decay(c)
    reach = dict(no_decay_weight=w_no, decay_weight=w_decay,
                 no_decay_accuracy=reachability(c, w_no), decay_accuracy=reachability(c, w_decay),
                 gain_one_max_accuracy=float(readout(1.0, .05, {**c, "readout_gain": 1.0}, noisy=False)[0]))
    min_acc = min(means.ab.min(), means.ac.min())
    spread = max(means.ab.max() - means.ab.min(), means.ac.max() - means.ac.min())
    uncensored = 1 - means.censored.max()
    passed = bool(reach["decay_accuracy"] >= c["reachability_target"] and
                  min_acc >= c["stage_a_min_accuracy"] and
                  spread <= c["stage_a_max_between_model_spread"] and
                  uncensored >= c["stage_a_min_uncensored_fraction"])
    fdf = pd.DataFrame(feasibility)
    fsum = fdf.groupby("model")[["ltd_occupancy", "net_ab_change", "ltd_degenerate"]].mean().to_dict() if len(fdf) else {}
    result = dict(version="0.3", smoke=smoke, reachability=reach,
                  acquisition_means=means.to_dict(), minimum_accuracy=float(min_acc),
                  maximum_between_model_spread=float(spread), minimum_uncensored_fraction=float(uncensored),
                  m3_family_feasibility=fsum,
                  criteria=dict(min_accuracy=c["stage_a_min_accuracy"], max_spread=c["stage_a_max_between_model_spread"],
                                min_uncensored=c["stage_a_min_uncensored_fraction"], reachability_target=c["reachability_target"]),
                  stage_a_pass=passed)
    if not smoke:
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
        df.to_csv(ROOT / "stage_a_records_v03.csv", index=False)
        fdf.to_csv(ROOT / "stage_a_ltd_feasibility_v03.csv", index=False)
    return result

def is_degenerate(model, p, rec, c):
    param = ((model in ("M2", "M4") and p["decay"] < .005) or
             (model == "M3b" and p["pbg"] < .05) or
             (model == "M5" and p["cap"] > 1.55) or
             (model == "M6" and p["phi"] < .05))
    behavior = model in LTD_MODELS and (rec["ltd_occupancy"] < c["m3_ltd_occupancy_min"] or rec["net_ab_change"] >= 0)
    return int(param or behavior)

def generate(c, smoke=False, heterogeneity=False, progress=True):
    rng = np.random.default_rng(c["seed"] + (100000 if heterogeneity else 0))
    nvec = 3 if smoke else c["vectors_per_class"]
    ndat = 2 if smoke else c["datasets_per_vector"]
    npart = 12 if smoke else c["participants_confirmatory"]
    records = []
    for model in CLASSES:
        if progress: print(f"Generating {model} datasets...", flush=True)
        for vector in range(nvec):
            p = sample_params(rng, c); group = f"{model}_v{vector:03d}"
            for dataset in range(ndat):
                rec = aggregate([participant(model, p, c, rng, heterogeneity) for _ in range(npart)])
                rec.update(model=model, group=group, dataset=f"{group}_d{dataset:02d}")
                rec["degenerate"] = is_degenerate(model, p, rec, c)
                records.append(rec)
    return pd.DataFrame(records)

def estimator(flexible, seed):
    if flexible:
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                      class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000,
                                                               class_weight="balanced", random_state=seed))

def aligned_proba(model, X, c):
    q = model.predict_proba(X); out = np.full((len(X), len(CLASSES)), c["probability_clip"])
    index = {name: i for i, name in enumerate(model.classes_)}
    for j, name in enumerate(CLASSES):
        if name in index: out[:, j] = q[:, index[name]]
    out = np.clip(out, c["probability_clip"], 1); return out / out.sum(axis=1, keepdims=True)

def cv_predictions(df, features, c, flexible=False):
    X = df[list(features)].to_numpy(); y = df.model.to_numpy(); groups = df.group.to_numpy()
    pred = np.zeros((len(y), len(CLASSES)))
    for fold, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=c["seed"]).split(X, y, groups)):
        model = estimator(flexible, c["seed"] + fold); model.fit(X[tr], y[tr]); pred[te] = aligned_proba(model, X[te], c)
    return pred

def cv_best_single(df, c):
    y = df.model.to_numpy(); groups = df.group.to_numpy(); pred = np.zeros((len(y), len(CLASSES))); chosen=[]
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=c["seed"])
    for fold, (tr, te) in enumerate(outer.split(df, y, groups)):
        train = df.iloc[tr]; yt = y[tr]; gt = groups[tr]; scores = {}
        for feature in SIGNATURE:
            X = train[list(STANDARD + (feature,))].to_numpy(); inner = np.zeros((len(tr), len(CLASSES)))
            inner_cv = StratifiedGroupKFold(3, shuffle=True, random_state=c["seed"] + fold)
            for inner_fold, (itr, iva) in enumerate(inner_cv.split(X, yt, gt)):
                m = estimator(False, c["seed"] + 100 + fold * 10 + inner_fold); m.fit(X[itr], yt[itr]); inner[iva] = aligned_proba(m, X[iva], c)
            scores[feature] = log_loss(yt, inner, labels=CLASSES)
        feature = min(scores, key=scores.get); chosen.append(feature)
        cols = list(STANDARD + (feature,)); m = estimator(False, c["seed"] + fold); m.fit(df.iloc[tr][cols], y[tr]); pred[te] = aligned_proba(m, df.iloc[te][cols], c)
    return pred, chosen

def true_losses(y, pred):
    yi = np.array([CLASSES.index(v) for v in y]); return -np.log(pred[np.arange(len(y)), yi])

def grouped_bootstrap(y, groups, pred_ref, pred_test, rng, n):
    delta = true_losses(y, pred_ref) - true_losses(y, pred_test); vals = np.empty(n)
    groups_by_class = {name: np.unique(groups[y == name]) for name in CLASSES}
    for k in range(n):
        pieces = []
        for name in CLASSES:
            available = groups_by_class[name]
            selected = rng.choice(available, len(available), replace=True)
            pieces.extend(delta[groups == g] for g in selected)
        vals[k] = np.mean(np.concatenate(pieces))
    return dict(mean=float(delta.mean()), lower=float(np.quantile(vals, .025)), upper=float(np.quantile(vals, .975)))

def region_losses(df, predictions):
    out = {}
    y = df.model.to_numpy()
    for name, mask in (("degenerate", df.degenerate.to_numpy() == 1), ("nondegenerate", df.degenerate.to_numpy() == 0)):
        if mask.sum():
            out[name] = {k: float(log_loss(y[mask], p[mask], labels=CLASSES)) for k, p in predictions.items()}
            out[name]["n_datasets"] = int(mask.sum())
    return out

def verify_behavioral_whitelist(features):
    return set(features).issubset(BEHAVIORAL_WHITELIST) and not set(features).intersection(LATENT_FIELDS)

def score(df, c, output_dir, smoke=False, heterogeneity=False):
    y = df.model.to_numpy(); groups = df.group.to_numpy()
    if not verify_behavioral_whitelist(BEHAVIORAL_WHITELIST):
        raise RuntimeError("Behavioral whitelist contains latent fields")
    predictions = {
        "standard": cv_predictions(df, STANDARD, c),
        "joint": cv_predictions(df, STANDARD + SIGNATURE, c),
        "repeated_condition": cv_predictions(df, REPEATED, c),
        "nonlinear_joint": cv_predictions(df, STANDARD + SIGNATURE, c, flexible=True),
        "behavioral_upper_bound": cv_predictions(df, BEHAVIORAL_WHITELIST, c, flexible=True),
    }
    predictions["best_single"], selected = cv_best_single(df, c)
    losses = {k: float(log_loss(y, p, labels=CLASSES)) for k, p in predictions.items()}
    gain = losses["standard"] - losses["joint"]
    raw_gain = losses["standard"] - losses["behavioral_upper_bound"]
    retention = 1.0 if raw_gain <= 0 or losses["behavioral_upper_bound"] >= losses["joint"] else gain / raw_gain
    reduction = gain / losses["standard"]
    rng = np.random.default_rng(c["seed"] + 1); nboot = 200 if smoke else c["bootstrap_resamples"]
    cis = {
        "joint_vs_standard": grouped_bootstrap(y, groups, predictions["standard"], predictions["joint"], rng, nboot),
        "joint_vs_best_single": grouped_bootstrap(y, groups, predictions["best_single"], predictions["joint"], rng, nboot),
        "joint_vs_repeated_condition": grouped_bootstrap(y, groups, predictions["repeated_condition"], predictions["joint"], rng, nboot),
    }
    stage = json.loads((ROOT / "stage_a_results_v03.json").read_text())
    savings_ok = bool(df.savings.std() > 1e-8 and df.naive_censored.mean() <= .05 and df.relearn_censored.mean() <= .05)
    point = bool(stage["stage_a_pass"] and savings_ok and reduction >= c["gate_logloss_reduction"] and retention >= c["gate_upper_bound_retention"])
    intervals = all(v["lower"] > 0 for v in cis.values())
    result = dict(version="0.3", smoke=smoke, heterogeneity=heterogeneity, losses=losses,
                  reduction_standard_to_joint=float(reduction), upper_bound_retention=float(retention),
                  grouped_bootstrap=cis, best_single_selected_by_outer_fold=selected,
                  savings_valid=savings_ok, censoring=dict(naive=float(df.naive_censored.mean()), relearning=float(df.relearn_censored.mean())),
                  degeneracy_fraction_by_model=df.groupby("model").degenerate.mean().to_dict(),
                  region_losses=region_losses(df, predictions), stage_a_pass=stage["stage_a_pass"],
                  point_gate=point, full_gate=bool((not smoke) and point and intervals),
                  criteria=dict(reduction_min=c["gate_logloss_reduction"], retention_min=c["gate_upper_bound_retention"],
                                all_three_grouped_bootstrap_lower_bounds_positive=True, primary_N=c["participants_confirmatory"]),
                  behavioral_upper_bound_features=list(BEHAVIORAL_WHITELIST), nonlinear_joint_diagnostic_only=True)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True); df.to_csv(out / "wp05_datasets_v03.csv", index=False)
    (out / "wp05_g2_results_v03.json").write_text(json.dumps(result, indent=2) + "\n")
    labels = np.array(CLASSES)[predictions["joint"].argmax(axis=1)]
    pd.DataFrame(confusion_matrix(y, labels, labels=CLASSES), index=CLASSES, columns=CLASSES).to_csv(out / "wp05_joint_confusion_v03.csv")
    return result

def hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in HASHED}

def verify_manifest():
    manifest = json.loads((ROOT / "freeze_manifest_v03.json").read_text())
    return manifest["sha256"] == hashes()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=ROOT / "wp05_config_v03.json")
    ap.add_argument("--stage-a", action="store_true"); ap.add_argument("--full", action="store_true")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--heterogeneity", action="store_true")
    ap.add_argument("--output-dir", default=ROOT / "wp05_results_v03"); args = ap.parse_args(); c = load_config(args.config)
    if args.stage_a:
        print(json.dumps(stage_a(c, smoke=args.smoke), indent=2)); return
    if not args.full: raise SystemExit("Choose --stage-a or --full")
    if not verify_manifest(): raise SystemExit("Freeze manifest mismatch; Stage B refused.")
    stage_path = ROOT / "stage_a_results_v03.json"
    if not stage_path.exists() or not json.loads(stage_path.read_text()).get("stage_a_pass"):
        raise SystemExit("Stage A has not passed; Stage B refused.")
    df = generate(c, smoke=args.smoke, heterogeneity=args.heterogeneity)
    print("Scoring frozen comparisons...", flush=True)
    print(json.dumps(score(df, c, args.output_dir, args.smoke, args.heterogeneity), indent=2))

if __name__ == "__main__":
    main()
