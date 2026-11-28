# Fraud complaints in Alteryx Designer

The fraud flag, monthly counts, company rates and spike rule of the BigQuery investigation in [analytics/](../analytics/), rebuilt as an Alteryx Designer workflow. A test in CI checks its three outputs against the BigQuery result files row for row.

- Workflow: [fraud_prep.yxmd](fraud_prep.yxmd), built in Alteryx Designer `2025.2`. It runs by hand in Designer; nothing is scheduled.
- Outputs: [output/](output/), three CSV files with exactly the columns of the BigQuery results they reproduce.
- Check: [tests/test_alteryx_outputs.py](../tests/test_alteryx_outputs.py), on every push and pull request.

![The workflow in Designer](img/canvas.png)

## What it does

| Branch | Tools | Output | Reproduces |
| --- | --- | --- | --- |
| Flag every complaint | Input Data (complaints, mapping) → Select → Formula (join key) → Join on product, issue and sub-issue | the flagged complaints, inside the workflow | `sql/00_flagged_view.sql` |
| Monthly counts | Summarize by month and product → Formula (share) → Sort → Multi-Row Formula (change from the month before) | `output/monthly.csv` | `q1_monthly.csv` |
| Company rates | Summarize by company → Filter (200 or more complaints) → Formula (rate and Wilson 95% interval) → Sort → Record ID → Multi-Row Formula (rank, ties share a rank) → Select | `output/company_rates.csv` | `q2_company_rates.csv` |
| Spike check | Companies × 8 months (Text Input, Append Fields) → Join to fraud counts → Union → Formula (months with no complaints count 0) → Sort → two Multi-Row Formulas (mean and sample standard deviation of the 3 months before) → Filter (April to August) → Formula (spike rule) → Sort → Record ID → Formula (biggest spike) → Sort → Select | `output/spikes.csv` | `q3_spikes.csv` |

The inputs are `build/analytics/complaints.csv`, the 125,220-row file loaded into BigQuery (`python -m analytics.export table`, no narrative text), and `analytics/fraud_mapping.csv`, the 103-row mapping that flags 5 issue and sub-issue values as fraud.

Two details carry the same rules as the SQL:

- **Blank sub-issues.** A blank sub-issue is empty in both files. The join key turns it into an empty string on both sides, as BigQuery's `IFNULL(sub_issue, '')` does, so every complaint finds its mapping row. The Join's unmatched outputs must both be empty.
- **Spike rule.** Every company with at least 200 complaints gets all 8 months, with 0 where it had no complaints. A month is a spike when its fraud complaints are at least 20 and above the mean of the 3 months before plus 2 × the larger of their sample standard deviation and the square root of the mean. Only April to August have 3 months before them. The biggest spike is the one with the largest excess over the mean, April to July.

## Checked against BigQuery

| Output | Compared with | Rows | Result |
| --- | --- | --- | --- |
| `output/monthly.csv` | `analytics/results/q1_monthly.csv` | 16 | All match |
| `output/company_rates.csv` | `analytics/results/q2_company_rates.csv` | 53 | All match |
| `output/spikes.csv` | `analytics/results/q3_spikes.csv` | 265 | All match: 7 spikes, the biggest Capital One in May |

The rules are those of the pandas recompute (`analytics/recompute.py`): counts, flags and ranks must match exactly, and a rate must be within rounding of the BigQuery value, since Designer writes rates unrounded. Each output must have exactly the result file's columns, in order, and one row per key. The test also checks that the workflow reads and writes only relative paths, so a fresh clone runs it as is, and that no Designer backup file is committed.

## Run log

The messages from the run that wrote the committed outputs, with paths shortened:

```
Input Data (1): 125220 records were read from "build\analytics\complaints.csv"
Input Data (4): 103 records were read from "analytics\fraud_mapping.csv"
Join (6): 125220 records were joined with 0 un-joined left records and 0 un-joined right records
Summarize (7): 125220 records were summarized to 16 groups
Summarize (12): 125220 records were summarized to 653 groups
Filter (13): 53 records were True and 600 were False
Append Fields (24): 53 target records generated 424 output records
Join (27): 417 records were joined with 7 un-joined left records and 2012 un-joined right records
Union (28): The field "fraud" is not present in all inputs.
Filter (33): 265 records were True and 159 were False
Output Data (11): 16 records were written to "alteryx\output\monthly.csv"
Output Data (20): 53 records were written to "alteryx\output\company_rates.csv"
Output Data (40): 265 records were written to "alteryx\output\spikes.csv"
```

The one warning is expected. The company-months with no complaints at all come out of the spike Join's left output without a fraud count; the Union passes them on with the field empty, and the next Formula sets it to 0. Without that step those months would drop out, and the 3-month windows after them would be wrong.

## Running it

1. Write the complaints file (it is gitignored with the rest of `build/`):

```
PYTHONUTF8=1 python -m analytics.export table
```

2. Open `alteryx/fraud_prep.yxmd` in Designer and run it. The outputs are written to `alteryx/output/`.
3. Check them:

```
python -m pytest -q tests/test_alteryx_outputs.py
```

Designer keeps each field's source file in the workflow's metadata as an absolute path from the machine it was saved on. Designer doesn't open those paths; the paths it reads and writes are relative. Designer also writes a backup copy on every save, `fraud_prep.bak`, which `.gitignore` leaves out.

## Wording

Call it a workflow that runs by hand in Designer, not an automated or scheduled pipeline. Fraud complaints are complaints filed under the 5 fraud categories of the mapping, not confirmed fraud. The spike check is a rule-based check, not anomaly detection, and a flagged company-month is not a fraud wave.
