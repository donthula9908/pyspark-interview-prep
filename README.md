# PySpark Interview Prep — Real Scenarios

[![PySpark](https://img.shields.io/badge/PySpark-E25A1C?style=flat&logo=apachespark&logoColor=white)](https://spark.apache.org)
[![Databricks](https://img.shields.io/badge/Databricks-FF3621?style=flat&logo=databricks&logoColor=white)](https://databricks.com)
[![Delta Lake](https://img.shields.io/badge/Delta_Lake-00ADD8?style=flat)](https://delta.io)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)

## Overview

Real PySpark patterns and interview scenarios from 6+ years of production data engineering. Not textbook examples — these are problems that come up in actual Databricks/Synapse Spark environments and in senior data engineer interviews at FAANG and enterprise companies.

Includes the `exceptAll` row-diff pattern, the `ORDER BY` optimisation that gave a **~9x throughput improvement**, window function scenarios, and Delta Lake anti-patterns to avoid.

---

## Topics

| Folder | What's Inside |
|--------|---------------|
| `scenarios/` | End-to-end PySpark problem scenarios with solutions |
| `optimisation/` | Performance tuning — partitioning, Z-ORDER, AQE, skew |
| `window-functions/` | Ranking, running totals, sessionisation, lead/lag |
| `delta-patterns/` | Merge, CDF, schema evolution, time travel |

---

## Scenario Index

| # | Scenario | Difficulty | Pattern |
|---|----------|------------|---------|
| 1 | Row-level diff between two DataFrames | Medium | `exceptAll` + schema comparison |
| 2 | Deduplicate with keep-latest logic | Medium | Window + `row_number` |
| 3 | Sessionise clickstream events | Hard | Window + cumulative sum |
| 4 | Slowly Changing Dimension Type 2 | Hard | Delta MERGE |
| 5 | Fix data skew on a large join | Hard | Salting technique |
| 6 | Flatten nested JSON at scale | Medium | `explode` + `schema_of_json` |
| 7 | Running total that resets on condition | Hard | Window + conditional aggregation |
| 8 | Find gaps in a time series | Medium | Lead/lag + date arithmetic |
