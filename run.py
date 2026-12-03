"""Run one reproducibility stage from the repository root with the active interpreter."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = {
    "extract": ["check_database", "01_audit", "02_timed_mimic", "03_followup", "04_decision",
                "05_transplant_check", "06_close", "07_transfer_features", "cohort_flow", "baseline"],
    "develop": ["20_preflight_v2", "21_nested_v2", "22_compact_v2", "23_lock_development_v2",
                "export_parameters", "check_frozen_scores"],
    "evaluate": ["24_evaluate_v2", "25_support_v2", "30_paired_publication",
                 "62_optimization_v9", "64_external_checks_v9", "check_anchors"],
    "supplement": ["50_transfer_history_support", "53_history_extension_features",
                   "54_history_extension_model develop", "54_history_extension_model evaluate",
                   "63_transfer_audit_v9", "69_close_science_v10"],
    "extension": ["76_temporal_capacity", "77_extension_figures"],
    "figures": ["standard_figures", "46_ridge_shap", "65_optimization_figure", "70_final_figures_v10", "69_close_science_v10 --plot-only"]
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--list", action="store_true", help="Print the sequence without running it.")
    args = parser.parse_args()
    names = list(STAGES) if args.stage == "all" else [args.stage]
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg")
    for name in names:
        for entry in STAGES[name]:
            script, *arguments = entry.split()
            path = ROOT / "scripts" / (script + ".py")
            print(f"[{name}] {entry}", flush=True)
            if not args.list:
                subprocess.run([sys.executable, str(path), *arguments], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()

