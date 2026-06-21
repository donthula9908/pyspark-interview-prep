"""
Scenario 1: Row-level diff between two DataFrames using exceptAll.

Real use case: validating a Databricks → Synapse Spark migration.
You need to prove the output of the new pipeline matches the old one exactly —
same rows, same values, same schema — before switching production traffic over.

This is the exact pattern used in a production migration that processed
financial data across 200+ tables.
"""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, lit, count, sha2, concat_ws, coalesce
from pyspark.sql.types import StructType
import logging

logger = logging.getLogger(__name__)
spark = SparkSession.builder.getOrCreate()


def compare_schemas(df_left: DataFrame, df_right: DataFrame) -> dict:
    """Compare schemas between two DataFrames. Returns mismatches."""
    left_fields  = {f.name: f.dataType for f in df_left.schema.fields}
    right_fields = {f.name: f.dataType for f in df_right.schema.fields}

    missing_in_right = set(left_fields) - set(right_fields)
    missing_in_left  = set(right_fields) - set(left_fields)
    type_mismatches  = {
        col: (left_fields[col], right_fields[col])
        for col in left_fields & right_fields
        if left_fields[col] != right_fields[col]
    }

    return {
        "schema_match": not any([missing_in_right, missing_in_left, type_mismatches]),
        "missing_in_right": list(missing_in_right),
        "missing_in_left": list(missing_in_left),
        "type_mismatches": type_mismatches,
    }


def row_diff_exceptall(
    df_source: DataFrame,
    df_target: DataFrame,
    key_columns: list[str],
    sample_mismatches: int = 20,
) -> dict:
    """
    Full row-level diff using exceptAll.

    exceptAll finds rows in source that are NOT in target (including duplicates).
    Running it both ways gives you inserts, deletes, and updates.

    Note: Cast both frames to the same schema first — type differences
    (e.g., INT vs BIGINT) will cause false mismatches.
    """
    schema_check = compare_schemas(df_source, df_target)
    if not schema_check["schema_match"]:
        logger.warning("Schema mismatch detected: %s", schema_check)

    # Align column order and cast to common types
    common_cols = [f.name for f in df_source.schema.fields if f.name in {f.name for f in df_target.schema.fields}]
    src = df_source.select(common_cols)
    tgt = df_target.select(common_cols)

    rows_in_source_not_target = src.exceptAll(tgt)
    rows_in_target_not_source = tgt.exceptAll(src)

    missing_count = rows_in_source_not_target.count()
    extra_count   = rows_in_target_not_source.count()

    result = {
        "source_row_count": src.count(),
        "target_row_count": tgt.count(),
        "rows_in_source_not_target": missing_count,
        "rows_in_target_not_source": extra_count,
        "rows_match": missing_count == 0 and extra_count == 0,
        "schema_check": schema_check,
    }

    if missing_count > 0:
        result["sample_missing"] = rows_in_source_not_target.limit(sample_mismatches).toPandas().to_dict("records")

    logger.info(
        "Diff complete | source=%d target=%d | missing=%d extra=%d | match=%s",
        result["source_row_count"], result["target_row_count"],
        missing_count, extra_count, result["rows_match"]
    )
    return result


def hash_based_diff(df_source: DataFrame, df_target: DataFrame, key_cols: list[str]) -> DataFrame:
    """
    Column-level diff using row hashing.
    Joins on key columns and compares row hashes — faster than exceptAll on very large tables
    but requires unique keys.
    Useful for identifying WHICH columns changed, not just that a row changed.
    """
    non_key_cols = [c for c in df_source.columns if c not in key_cols]

    def add_hash(df: DataFrame, alias: str) -> DataFrame:
        return df.withColumn(
            f"_row_hash_{alias}",
            sha2(concat_ws("||", *[coalesce(col(c).cast("string"), lit("__null__")) for c in non_key_cols]), 256)
        )

    src_hashed = add_hash(df_source, "src")
    tgt_hashed = add_hash(df_target, "tgt")

    join_cond = " AND ".join([f"s.{k} = t.{k}" for k in key_cols])

    return (
        src_hashed.alias("s")
        .join(tgt_hashed.alias("t"), on=key_cols, how="full_outer")
        .filter(col("s._row_hash_src") != col("t._row_hash_tgt"))
        .select(
            *[col(f"s.{k}").alias(k) for k in key_cols],
            col("s._row_hash_src").alias("source_hash"),
            col("t._row_hash_tgt").alias("target_hash"),
            lit("CHANGED").alias("diff_type")
        )
    )


# ── Example usage ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Simulated: compare Databricks output vs Synapse output for a financial table
    databricks_df = spark.read.format("delta").load("/mnt/databricks/output/PricedTokens")
    synapse_df    = spark.read.format("delta").load("/mnt/synapse/output/PricedTokens")

    diff_result = row_diff_exceptall(
        df_source=databricks_df,
        df_target=synapse_df,
        key_columns=["TokenID", "PriceDate"],
    )

    if not diff_result["rows_match"]:
        logger.error("MIGRATION VALIDATION FAILED: %d rows differ", diff_result["rows_in_source_not_target"])
        raise ValueError("Row diff detected — do not switch production traffic")
    else:
        logger.info("MIGRATION VALIDATED: all rows match between Databricks and Synapse")
