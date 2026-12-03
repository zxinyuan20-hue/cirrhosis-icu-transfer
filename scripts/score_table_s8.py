"""Score the rounded full-model equation from the reader's Word copy of Additional file 2."""
import argparse
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from transfer_ridge_inference import ROOT, FULL, predict_transfer, validate_model

NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
LABELS = ["Age", "ICU duration (log1p h)", "Heart rate", "Mean arterial pressure",
          "Respiratory rate", "Oxygen saturation", "Albumin", "Total bilirubin (ln)",
          "INR (ln)", "Creatinine (ln)", "Sodium", "Blood urea nitrogen (ln)",
          "Platelets (ln)", "White blood cells (ln)", "Hemoglobin"]


def text(element):
    return "".join(t.text or "" for t in element.iter(NS + "t"))


def load_table(path):
    with ZipFile(path) as document:
        body = ET.fromstring(document.read("word/document.xml")).find(NS + "body")
    blocks = list(body)
    for i, block in enumerate(blocks[:-2]):
        if block.tag != NS + "p" or not text(block).startswith("Table S8."):
            continue
        table, note = blocks[i+1:i+3]
        if table.tag != NS + "tbl":
            break
        rows = [[text(c).strip() for c in row.findall(NS + "tc")] for row in table.findall(NS + "tr")]
        if rows[0][1:] != ["Imputation median", "Training mean", "Training SD", "Coefficient"]:
            break
        if [r[0] for r in rows[1:]] != LABELS or any(len(r) != 5 for r in rows):
            break
        intercept = re.search(r"Intercept\s*=\s*([+−-]?\d+(?:\.\d+)?)", text(note))
        if not intercept:
            break
        columns = list(zip(*[[float(v.replace("−", "-")) for v in r[1:]] for r in rows[1:]]))
        spec = dict(zip(["median", "center", "scale", "coefficient"], map(list, columns)))
        spec.update(inputs=FULL, intercept=float(intercept[1].replace("−", "-")))
        params = {"models": {"full": spec},
                  "variables": json.loads((ROOT / "specifications/measurement_rules.json").read_text(encoding="utf8"))}
        validate_model(params, "full")
        return params
    raise ValueError("Could not identify the full five-column Table S8, its 15 predictors and intercept in this DOCX.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    a = parser.parse_args()
    print(predict_transfer(json.loads(a.input.read_text(encoding="utf-8-sig")), "full", load_table(a.supplement)))

