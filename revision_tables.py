"""Small result tables shared by the revised notebook and review checks."""
import pandas as pd

GROUP_LABELS = {
    "all": "All inspections", "reinspection": "Reinspection",
    "non_reinspection": "Other inspections", "with_history": "Matched history",
    "cold_start": "No matched history",
}


def comparison(report, keys, *, horizon="quarterly"):
    results = report[horizon]
    reference = results["full_history"]["mean_macro_f1"]
    rows = []
    for key in keys:
        total = results[key]["groups"]["all"]
        recheck = results[key]["groups"]["reinspection"]
        other = results[key]["groups"]["non_reinspection"]
        rows.append({"Model or decision rule": report["labels"][key],
                     "Mean Macro-F1": results[key]["mean_macro_f1"],
                     "Worst Macro-F1": results[key]["worst_macro_f1"],
                     "Δ vs reference": results[key]["mean_macro_f1"] - reference,
                     "Fail F1": total["fail_f1"], "Fail recall": total["fail_recall"],
                     "Recheck precision": recheck["fail_precision"], "Recheck recall": recheck["fail_recall"],
                     "Recheck F1": recheck["fail_f1"], "Other Fail recall": other["fail_recall"],
                     "FP": total["fp"], "FN": total["fn"]})
    return pd.DataFrame(rows).set_index("Model or decision rule")


def evaluation_table(groups, keys=tuple(GROUP_LABELS)):
    return (pd.DataFrame(
        {"Group": GROUP_LABELS[key], "n": g["n"], "Fail %": 100 * g["fail_rate"],
         "Macro-F1": g["macro_f1"], "non-Fail precision": g["pass_precision"],
         "non-Fail recall": g["pass_recall"], "non-Fail F1": g["pass_f1"],
         "Fail precision": g["fail_precision"], "Fail recall": g["fail_recall"], "Fail F1": g["fail_f1"],
         "TN": g["tn"], "FP": g["fp"], "FN": g["fn"], "TP": g["tp"]}
        for key in keys if (g := groups.get(key)) is not None).set_index("Group"))


def paired_comparison(report):
    quarter = {row["model"]: row for row in report["bootstrap_quarterly"]["models"]}
    short = {row["model"]: row for row in report["bootstrap_short"]["models"]}
    return pd.DataFrame(
        {"Model or decision rule": report["labels"][key],
         "Quarterly delta": quarter[key]["delta"],
         "Quarterly 95% CI": "[{:+.4f}, {:+.4f}]".format(*quarter[key]["delta_ci"]),
         "28-day mean": report["short"][key]["mean_macro_f1"],
         "28-day worst": report["short"][key]["worst_macro_f1"],
         "28-day delta": short[key]["delta"],
         "28-day 95% CI": "[{:+.4f}, {:+.4f}]".format(*short[key]["delta_ci"])}
        for key in report["short"] if "_floor_" not in key).set_index("Model or decision rule")
