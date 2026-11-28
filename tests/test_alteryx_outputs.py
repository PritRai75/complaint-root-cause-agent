"""The Alteryx workflow's outputs must match the BigQuery results row for row.

alteryx/fraud_prep.yxmd rebuilds the fraud flag, the monthly counts (Q1), the
company rates (Q2) and the spike rule (Q3) in Alteryx Designer and writes three
CSVs to alteryx/output/. Each must have exactly the columns of its BigQuery
result file, in the same order, one row per key, and the same values under the
rules of analytics/recompute.py (decision 57): counts and flags exactly, a
rate within half a unit of the result file's last decimal. Designer writes
unrounded doubles and True/False, which those rules accept.

The comparison tests skip until the outputs are committed; the tests of the
comparison itself run on the result files and always run.
"""
import os
import re
import subprocess
import xml.etree.ElementTree as ET

import pandas as pd
import pytest

from analytics import recompute as rc

ALTERYX_DIR = "alteryx"
OUTPUT_DIR = os.path.join(ALTERYX_DIR, "output")
WORKFLOW = os.path.join(ALTERYX_DIR, "fraud_prep.yxmd")
# result name: (Alteryx output, BigQuery result file, expected rows)
OUTPUTS = {
    "q1": ("monthly.csv", "q1_monthly.csv", 16),
    "q2": ("company_rates.csv", "q2_company_rates.csv", 53),
    "q3": ("spikes.csv", "q3_spikes.csv", 265),
}


def load(path):
    """An Alteryx CSV as text cells; utf-8-sig drops a byte-order mark if Designer wrote one."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def problems(name, out_path, result_path):
    """Every way the output differs from the BigQuery result file, as lines."""
    _, keys, floats = rc.RESULTS[name]
    mine = load(out_path)
    theirs = load(result_path)
    if list(mine.columns) != list(theirs.columns):
        return [f"columns {list(mine.columns)}, expected {list(theirs.columns)}"]
    dup = mine.duplicated(keys, keep=False)
    if dup.any():
        return [f"{int(dup.sum())} rows share a key {keys}"]
    for col in floats:
        bad = mine[col].ne("") & pd.to_numeric(mine[col], errors="coerce").isna()
        if bad.any():
            return [f"{col}: not a number: {mine.loc[bad, col].iloc[0]!r}"]
        mine[col] = pd.to_numeric(mine[col], errors="coerce")
    return rc.compare(name, mine, result_path)


def output_path(name):
    return os.path.join(OUTPUT_DIR, OUTPUTS[name][0])


def result_path(name):
    return os.path.join(rc.RESULTS_DIR, OUTPUTS[name][1])


# The comparison itself, on the result files (always runs).

@pytest.mark.parametrize("name", list(OUTPUTS))
def test_a_result_file_matches_itself(name):
    assert problems(name, result_path(name), result_path(name)) == []


def test_designer_formats_pass(tmp_path):
    """Unrounded doubles, True/False, an empty first change and a BOM are all accepted."""
    q1 = load(result_path("q1"))
    q1["fraud_share"] = (q1["fraud"].astype(int) / q1["complaints"].astype(int)).map(repr)
    p = tmp_path / "monthly.csv"
    q1.to_csv(p, index=False, encoding="utf-8-sig", lineterminator="\r\n")
    assert problems("q1", p, result_path("q1")) == []

    q3 = load(result_path("q3"))
    for col in ("is_spike", "is_biggest"):
        q3[col] = q3[col].map({"true": "True", "false": "False"})
    p = tmp_path / "spikes.csv"
    q3.to_csv(p, index=False)
    assert problems("q3", p, result_path("q3")) == []


def test_a_changed_count_is_caught(tmp_path):
    q2 = load(result_path("q2"))
    q2.loc[0, "fraud"] = str(int(q2.loc[0, "fraud"]) + 1)
    p = tmp_path / "company_rates.csv"
    q2.to_csv(p, index=False)
    diffs = problems("q2", p, result_path("q2"))
    assert len(diffs) == 1 and "fraud" in diffs[0]


def test_a_rate_off_by_more_than_rounding_is_caught(tmp_path):
    q1 = load(result_path("q1"))
    q1.loc[0, "fraud_share"] = str(float(q1.loc[0, "fraud_share"]) + 0.0001)
    p = tmp_path / "monthly.csv"
    q1.to_csv(p, index=False)
    assert len(problems("q1", p, result_path("q1"))) == 1


def test_a_flipped_spike_flag_is_caught(tmp_path):
    q3 = load(result_path("q3"))
    i = q3.index[q3["is_spike"] == "true"][0]
    q3.loc[i, "is_spike"] = "false"
    p = tmp_path / "spikes.csv"
    q3.to_csv(p, index=False)
    assert len(problems("q3", p, result_path("q3"))) == 1


def test_missing_extra_and_duplicate_rows_are_caught(tmp_path):
    q3 = load(result_path("q3"))
    p = tmp_path / "spikes.csv"
    q3.iloc[1:].to_csv(p, index=False)
    assert problems("q3", p, result_path("q3"))
    pd.concat([q3, q3.iloc[[0]]]).to_csv(p, index=False)
    assert "share a key" in problems("q3", p, result_path("q3"))[0]


def test_extra_renamed_or_reordered_columns_are_caught(tmp_path):
    q1 = load(result_path("q1"))
    p = tmp_path / "monthly.csv"
    q1.assign(RecordID="1").to_csv(p, index=False)
    assert "columns" in problems("q1", p, result_path("q1"))[0]
    q1.rename(columns={"fraud": "Sum_fraud"}).to_csv(p, index=False)
    assert "columns" in problems("q1", p, result_path("q1"))[0]
    q1[list(reversed(q1.columns))].to_csv(p, index=False)
    assert "columns" in problems("q1", p, result_path("q1"))[0]


def test_a_text_rate_is_caught(tmp_path):
    q2 = load(result_path("q2"))
    q2.loc[0, "fraud_rate"] = "51.6%"
    p = tmp_path / "company_rates.csv"
    q2.to_csv(p, index=False)
    assert "not a number" in problems("q2", p, result_path("q2"))[0]


# The committed Alteryx outputs (skip until they exist).

@pytest.mark.parametrize("name", list(OUTPUTS))
def test_alteryx_output_matches_bigquery(name):
    path = output_path(name)
    if not os.path.exists(path):
        pytest.skip(f"{path} not committed yet")
    assert len(load(path)) == OUTPUTS[name][2]
    diffs = problems(name, path, result_path(name))
    assert diffs == [], f"{path} differs from {result_path(name)}: {diffs[:10]}"


def test_alteryx_spikes_flag_the_same_seven():
    path = output_path("q3")
    if not os.path.exists(path):
        pytest.skip(f"{path} not committed yet")
    q3 = load(path)
    spikes = q3[q3["is_spike"].str.lower() == "true"]
    biggest = q3[q3["is_biggest"].str.lower() == "true"]
    assert len(spikes) == 7
    assert biggest[["company", "month"]].values.tolist() == [
        ["CAPITAL ONE FINANCIAL CORPORATION", "2026-05-01"]]


def file_paths(xml_text):
    """The paths Designer reads and writes: the text of every non-empty <File>
    element (Input Data and Output Data). Some tools keep an empty <File />,
    which is not a path. A path may carry options after '|||'."""
    root = ET.fromstring(xml_text.encode("utf-8"))
    paths = [(el.text or "").split("|||")[0].strip() for el in root.iter("File")]
    return [p for p in paths if p]


def is_absolute(path):
    p = path.replace("/", "\\")
    return bool(re.match(r"^[A-Za-z]:\\", p)) or p.startswith("\\\\")


def test_file_paths_are_read_from_file_elements_only():
    xml = ("<AlteryxDocument><Nodes><Node><Configuration>"
           "<File FileFormat=\"0\">..\\build\\analytics\\complaints.csv</File>"
           "</Configuration><MetaInfo><RecordInfo>"
           "<Field name=\"product\" source=\"File: C:\\Users\\x\\complaints.csv\"/>"
           "</RecordInfo></MetaInfo></Node><Node><Configuration>"
           "<File>C:\\Users\\x\\out.csv|||opts</File></Configuration></Node>"
           "<Node><Configuration><File /><File FileFormat=\"0\"></File></Configuration></Node></Nodes>"
           "</AlteryxDocument>")
    paths = file_paths(xml)
    assert paths == ["..\\build\\analytics\\complaints.csv", "C:\\Users\\x\\out.csv"]
    assert [is_absolute(p) for p in paths] == [False, True]
    assert is_absolute("\\\\server\\share\\a.csv") and not is_absolute("output\\a.csv")


def test_workflow_uses_relative_paths_and_writes_the_three_outputs():
    """Every path Designer reads or writes is relative, so a fresh clone runs as is.
    Field metadata (source="File: ...") records where a field came from and is
    rewritten by Designer on every save; it isn't a path Designer opens."""
    if not os.path.exists(WORKFLOW):
        pytest.skip(f"{WORKFLOW} not committed yet")
    with open(WORKFLOW, encoding="utf-8-sig") as f:
        paths = file_paths(f.read())
    absolute = [p for p in paths if is_absolute(p)]
    assert absolute == [], f"absolute paths in the workflow: {absolute}"
    names = sorted(p.replace("/", "\\").rsplit("\\", 1)[-1].lower() for p in paths)
    assert names == sorted(["complaints.csv", "fraud_mapping.csv"]
                           + [o for o, _, _ in OUTPUTS.values()])


def committed_files(top):
    """Files git tracks under top; outside a git checkout, every file on disk."""
    try:
        out = subprocess.run(["git", "ls-files", "--", top], capture_output=True,
                             text=True, check=True).stdout
        return [line.rsplit("/", 1)[-1] for line in out.splitlines() if line]
    except (OSError, subprocess.CalledProcessError):
        return [f for _, _, files in os.walk(top) for f in files]


def test_no_designer_temp_or_backup_files_committed():
    if not os.path.isdir(ALTERYX_DIR):
        pytest.skip(f"{ALTERYX_DIR}/ not committed yet")
    stray = [f for f in committed_files(ALTERYX_DIR)
             if f.lower().endswith((".bak", ".lnk", ".tmp", ".yxzp"))]
    assert stray == []


def test_outputs_are_the_only_csvs_and_hold_no_narrative_text():
    names = sorted(f for f in os.listdir(OUTPUT_DIR)
                   if not f.startswith(".")) if os.path.isdir(OUTPUT_DIR) else []
    if not names:
        pytest.skip(f"no files in {OUTPUT_DIR} yet")
    assert names == sorted(o for o, _, _ in OUTPUTS.values())
    for n in names:
        cols = load(os.path.join(OUTPUT_DIR, n)).columns
        assert not any("narrative" in c.lower() for c in cols)

