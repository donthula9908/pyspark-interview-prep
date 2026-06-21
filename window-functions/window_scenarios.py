"""
PySpark Window Function scenarios — real interview questions with solutions.
"""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, row_number, rank, dense_rank, lag, lead, sum as spark_sum,
    avg, max as spark_max, min as spark_min, count, when, lit,
    unix_timestamp, datediff, first, last, ntile, percent_rank
)
from pyspark.sql.window import Window

spark = SparkSession.builder.getOrCreate()


# ── Q1: Top N per group ───────────────────────────────────────────────────────

def top_n_per_group(df: DataFrame, partition_col: str, order_col: str, n: int = 3) -> DataFrame:
    """
    Top N rows per group. Classic interview question.
    Use row_number (not rank) when you want exactly N rows, no ties.
    """
    w = Window.partitionBy(partition_col).orderBy(col(order_col).desc())
    return df.withColumn("_rn", row_number().over(w)).filter(col("_rn") <= n).drop("_rn")


# ── Q2: Running total that resets on a condition ──────────────────────────────

def running_total_with_reset(df: DataFrame, group_col: str, value_col: str, reset_col: str) -> DataFrame:
    """
    Running total that resets to 0 when reset_col == True.
    Tricky: standard cumsum doesn't reset. Solution: track reset groups first.
    """
    w_ordered = Window.partitionBy(group_col).orderBy("event_date")

    return (
        df
        .withColumn("_reset_group", spark_sum(when(col(reset_col), 1).otherwise(0)).over(w_ordered))
        .withColumn(
            "running_total",
            spark_sum(value_col).over(
                Window.partitionBy(group_col, "_reset_group").orderBy("event_date")
            )
        )
        .drop("_reset_group")
    )


# ── Q3: Sessionise events (gap > N minutes = new session) ─────────────────────

def sessionise_events(df: DataFrame, user_col: str, time_col: str, gap_minutes: int = 30) -> DataFrame:
    """
    Convert a stream of user events into sessions.
    A new session starts when gap between consecutive events > gap_minutes.
    """
    w = Window.partitionBy(user_col).orderBy(time_col)
    gap_seconds = gap_minutes * 60

    return (
        df
        .withColumn("_prev_ts", lag(time_col).over(w))
        .withColumn(
            "_gap_seconds",
            unix_timestamp(col(time_col)) - unix_timestamp(col("_prev_ts"))
        )
        .withColumn(
            "_new_session_flag",
            when(col("_prev_ts").isNull() | (col("_gap_seconds") > gap_seconds), 1).otherwise(0)
        )
        .withColumn("session_number", spark_sum("_new_session_flag").over(w))
        .drop("_prev_ts", "_gap_seconds", "_new_session_flag")
    )


# ── Q4: Find gaps in a time series ────────────────────────────────────────────

def find_time_series_gaps(df: DataFrame, id_col: str, date_col: str) -> DataFrame:
    """
    Identify gaps in a daily time series.
    Returns rows where the gap to the previous date is > 1 day.
    """
    w = Window.partitionBy(id_col).orderBy(date_col)
    return (
        df
        .withColumn("prev_date", lag(date_col).over(w))
        .withColumn("days_gap", datediff(col(date_col), col("prev_date")))
        .filter(col("days_gap") > 1)
        .select(id_col, "prev_date", date_col, "days_gap")
    )


# ── Q5: Median per group (no built-in in old Spark) ───────────────────────────

def median_per_group(df: DataFrame, group_col: str, value_col: str) -> DataFrame:
    """
    Approximate median per group using percentile_approx.
    Use ntile(2) trick for exact median if needed on small datasets.
    """
    from pyspark.sql.functions import percentile_approx
    return df.groupBy(group_col).agg(
        percentile_approx(value_col, 0.5).alias("median"),
        percentile_approx(value_col, [0.25, 0.75]).alias("iqr_bounds"),
    )


# ── Q6: Compare row to previous and next (lead/lag) ──────────────────────────

def add_prev_next_values(df: DataFrame, partition_col: str, order_col: str, value_col: str) -> DataFrame:
    """Add previous and next row values. Common in trend analysis and anomaly detection."""
    w = Window.partitionBy(partition_col).orderBy(order_col)
    return (
        df
        .withColumn("prev_value", lag(value_col).over(w))
        .withColumn("next_value", lead(value_col).over(w))
        .withColumn("pct_change_from_prev",
            when(col("prev_value").isNotNull() & (col("prev_value") != 0),
                 (col(value_col) - col("prev_value")) / col("prev_value") * 100
            ).otherwise(lit(None))
        )
    )
