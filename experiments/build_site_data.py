"""Collect experiment results into site/data/summary.json and copy figures into the site."""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = lambda name: json.load(open(os.path.join(ROOT, "results", name)))


def count_tests():
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT,
                         capture_output=True, text=True).stdout
    for line in out.splitlines()[::-1]:
        if "tests collected" in line or "test collected" in line:
            return int(line.split()[0])
    return None


def main():
    cod, sen, l3, wi, sh = R("codesign.json"), R("sensitivity.json"), R("llama3_check.json"), R("whatif.json"), R("sharding.json")
    cpu = R("validation_cpu.json")
    gold = json.load(open(os.path.join(ROOT, "tests", "js", "golden.json")))
    sse = next(s for s in cod["solvers"] if s["model"] == "sse")
    summary = dict(
        tests=count_tests(),
        parity_cases={k: len(v) for k, v in gold.items()},
        codesign=dict(space=cod["space_size"], sse=sse, solvers=cod["solvers"], robustness=cod["robustness"]),
        sensitivity={k: v for k, v in sen.items() if k != "samples"},
        llama3=[dict(gpus=x["gpus"], vpp=x["vpp"], recompute=x["recompute"], mfu=x["mfu"], fits=x["fits"],
                     reported=x["reported"]) for x in l3],
        whatif=wi,
        sharding=dict(summary=sh["summary"], dlrm_tables=sh["dlrm_tables"]),
        cpu=dict(calibration=cpu["calibration"], refinement=cpu["refinement"], roofline=cpu["roofline"],
                 refined=cpu["refined"], device=cpu["info"]["device_name"]),
    )
    os.makedirs(os.path.join(ROOT, "site", "data"), exist_ok=True)
    with open(os.path.join(ROOT, "site", "data", "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    dst = os.path.join(ROOT, "site", "assets")
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(os.path.join(ROOT, "figures")):
        if f.endswith(".png"):
            shutil.copy(os.path.join(ROOT, "figures", f), os.path.join(dst, f))
    print("tests", summary["tests"], "parity", summary["parity_cases"])


if __name__ == "__main__":
    main()
