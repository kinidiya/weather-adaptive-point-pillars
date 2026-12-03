"""Pull one finished continuation stage from Great Lakes into the repo, then commit and push.

Run on the Mac from anywhere, after a stage job prints ALL DONE:
    python3 sync_stage.py a        # stages a, b = runs frcnn_cont_a, _b
    python3 sync_stage.py b --curve-only   # stage still mid-schedule: push only the training curve

- training/results_full_history.csv gets the stage's epochs appended, numbered on from the
  previous stage (the 11-epoch run is stage "base"), and the training plots are redrawn from it.
- condition_evaluation/, training/results.csv, args.json and predictions.json are replaced only
  when the stage beats the current overall val mAP50-95; otherwise only the history and README move.
- README gets one line per stage.
"""
import csv, shutil, subprocess, sys, tempfile
from pathlib import Path

STAGE = sys.argv[1]
CURVE_ONLY = "--curve-only" in sys.argv
GL = "greatlakes"
REMOTE = f"/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/karvan/rob535_frcnn/runs/frcnn_cont_{STAGE}"
DELIV = Path(__file__).resolve().parents[1]
REPO = DELIV.parents[1]
TEAM_PRED = REPO / "results/faster_rcnn_finetuned/predictions.json"


def run(*cmd, cwd=REPO):
    print("+", " ".join(cmd)); subprocess.run(cmd, cwd=cwd, check=True)


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def overall(team_csv):
    for r in read(team_csv):
        if r["subset"] == "all" and r["classes"] == "10":
            return float(r["mAP50-95"]), float(r["mAP50"])


tmp = Path(tempfile.mkdtemp(prefix=f"frcnn_{STAGE}_"))
out = tmp / "out"
old95, old50 = overall(DELIV / "condition_evaluation/team_condition_results.csv")
if CURVE_ONLY:
    (out / "training").mkdir(parents=True)
    run("scp", "-q", f"{GL}:{REMOTE}/results.csv", str(out / "training/results.csv"))
    last = read(out / "training/results.csv")[-1]
    new95, new50 = float(last["metrics/mAP50-95(B)"]), float(last["metrics/mAP50(B)"])
else:
    run("scp", "-q", "-r", f"{GL}:{REMOTE}/out", str(tmp))
    new95, new50 = overall(out / "condition_evaluation/team_condition_results.csv")

# full training history across stages
hist_p = DELIV / "training/results_full_history.csv"
if hist_p.exists():
    hist = read(hist_p)
else:
    hist = [dict(r, stage="base") for r in read(DELIV / "training/results.csv")]
hist = [r for r in hist if r["stage"] != STAGE]          # rerunnable
off_ep = max(int(r["epoch"]) for r in hist)
off_t = max(float(r["time"]) for r in hist)
stage_rows = read(out / "training/results.csv")
for r in stage_rows:
    r = dict(r, stage=STAGE)
    r["epoch"] = str(int(r["epoch"]) + off_ep)
    r["time"] = f"{float(r['time']) + off_t:.2f}"
    hist.append(r)
fields = list(hist[0].keys())
fields = [f for f in fields if f != "stage"] + ["stage"]
with open(hist_p, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(hist)
total = max(int(r["epoch"]) for r in hist)

better = new95 > old95 and not CURVE_ONLY
if better:
    shutil.rmtree(DELIV / "condition_evaluation")
    shutil.copytree(out / "condition_evaluation", DELIV / "condition_evaluation")
    for fn in ("results.csv", "args.json"):
        shutil.copy(out / "training" / fn, DELIV / "training" / fn)
    shutil.copy(out / "predictions.json", TEAM_PRED)
    # keep the team files (ground truth, low-conf boxes, summary, confusion) in step with the new predictions
    run(sys.executable, str(DELIV.parent / "finetuned_team_files.py"))

# training plots from the full history
pr = tmp / "plotrun"; pr.mkdir()
with open(pr / "results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=[k for k in fields if k != "stage"], extrasaction="ignore")
    w.writeheader(); w.writerows(hist)
run(sys.executable, str(DELIV / "scripts/generate_plots.py"), "--run", str(pr), "--deliverables", str(DELIV))

# README stage line
readme = DELIV / "README.md"
s = readme.read_text()
head = "## Continuation stages"
if head not in s:
    s = s.replace("## Layout", f"{head}\n\nEach stage starts from the previous best weights with a fresh lr schedule "
                  "(warm restart) sized to one Great Lakes job. The deliverables hold the best stage so far; "
                  "`training/results_full_history.csv` has every epoch.\n\n## Layout", 1)
if CURVE_ONLY:
    line = (f"- Stage {STAGE}: in progress, {len(stage_rows)} epochs so far (total {total}); last val mAP50-95 "
            f"{new95:.3f} is mid-schedule (lr still high), not a final result\n")
else:
    line = (f"- Stage {STAGE}: {len(stage_rows)} epochs (total {total}), val mAP50 {new50:.3f}, mAP50-95 {new95:.3f}"
            f"{' (now the deliverable)' if better else f' (kept previous, {old95:.3f})'}\n")
lines = [l for l in s.split("\n## Layout")[0].splitlines(keepends=True) if not l.startswith(f"- Stage {STAGE}:")]
s = "".join(lines).rstrip("\n") + "\n" + line + "\n## Layout" + s.split("\n## Layout", 1)[1]
readme.write_text(s)

msg = (f"Faster R-CNN continuation stage {STAGE}: {total} epochs total, val mAP50-95 {new95:.3f}"
       f"{' (mid-schedule curve only)' if CURVE_ONLY else '' if better else ' (previous result kept)'}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
run("git", "add", "-A", str(DELIV), str(TEAM_PRED.parent))
run("git", "commit", "-q", "-m", msg)
run("git", "pull", "--rebase", "-q")
run("git", "push", "-q", "origin", "main")
print(f"SYNCED stage {STAGE}: total {total} epochs, mAP50 {new50:.4f} mAP50-95 {new95:.4f}, "
      f"{'replaced' if better else 'kept'} deliverable (was {old95:.4f})")
shutil.rmtree(tmp)
