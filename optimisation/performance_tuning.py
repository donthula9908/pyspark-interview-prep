"""
PySpark performance tuning patterns.
Real optimisations from production — including the ORDER BY pattern that delivered
~9x throughput improvement on a financial data pipeline.
"""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, spark_partition_id, count, lit, rand
import logging

logger = logging.getLogger(__name__)
spark = SparkSession.builder.getOrCreate()


# ── PATTERN 1: The ORDER BY cache-load optimisation ───────────────────────────

def optimise_cache_load_with_orderby(df: DataFrame, partition_key: str) -> DataFrame:
    """
    Adding ORDER BY on the partition key dramatically improves cache hit rate
    when rows for the same key are co-located.

    Real result: ~9x throughput improvement on a PricedTokens table
    by adding ORDER BY partitionKey — single line change.

    Why it works: when Spark reads sequentially ordered data, the block cache
    is much more effective. Rows for the same partition key are adjacent on disk,
    reducing redundant cache evictions.
    """
    return df.orderBy(partition_key)


# ── PATTERN 2: Fix data skew with salting ────────────────────────────────────

def join_with_salting(
    df_large: DataFrame,
    df_small: DataFrame,
    join_key: str,
    salt_factor: int = 10,
) -> DataFrame:
    """
    Salting technique for skewed joins.
    When one key (e.g., 'UNKNOWN' customer) has millions of rows,
    all those rows land on one executor, causing massive skew.

    Fix: add a random salt to the large side, replicate the small side.
    """
    from pyspark.sql.functions import monotonically_increasing_id, explode, array

    # Add random salt to the large DataFrame
    df_large_salted = df_large.withColumn(
        "_salt", (rand() * salt_factor).cast("int")
    ).withColumn(
        f"{join_key}_salted",
        col(join_key).cast("string").concat(lit("_")).concat(col("_salt").cast("string"))
    )

    # Replicate the small DataFrame for each salt value
    df_small_replicated = df_small.withColumn(
        "_salt_array", array([lit(i) for i in range(salt_factor)])
    ).withColumn("_salt", explode("_salt_array")).withColumn(
        f"{join_key}_salted",
        col(join_key).cast("string").concat(lit("_")).concat(col("_salt").cast("string"))
    ).drop("_salt_array", "_salt")

    return df_large_salted.join(df_small_replicated, f"{join_key}_salted", "left").drop(
        f"{join_key}_salted", "_salt"
    )


# ── PATTERN 3: Diagnose partition skew ───────────────────────────────────────

def diagnose_skew(df: DataFrame, label: str = "") -> None:
    """Print partition size distribution — use before/after repartition to check balance."""
    skew_df = (
        df.withColumn("partition_id", spark_partition_id())
        .groupBy("partition_id")
        .agg(count("*").alias("row_count"))
        .orderBy(col("row_count").desc())
    )
    stats = skew_df.agg(
        {"row_count": "max"},
        {"row_count": "min"},
        {"row_count": "avg"},
    ).collect()[0]
    logger.info(
        "[%s] Partitions=%d | max=%d | min=%d | avg=%.0f | skew_ratio=%.1fx",
        label, df.rdd.getNumPartitions(),
        stats["max(row_count)"], stats["min(row_count)"], stats["avg(row_count)"],
        stats["max(row_count)"] / max(stats["avg(row_count)"], 1)
    )


# ── PATTERN 4: Adaptive Query Execution tuning ───────────────────────────────

def configure_aqe(spark: SparkSession, coalesce_partitions: bool = True) -> None:
    """
    Enable and tune AQE for better runtime optimisation.
    AQE can automatically coalesce small partitions after shuffles,
    switch join strategies based on runtime stats, and handle skew joins.
    """
    spark.conf.set("spark.sql.adaptive.enabled", "true")
    spark.conf.set("spark.sql.adaptive.coalescePartitions.enabled", str(coalesce_partitions).lower())
    spark.conf.set("spark.sql.adaptive.coalescePartitions.minPartitionNum", "1")
    spark.conf.set("spark.sql.adaptive.advisoryPartitionSizeInBytes", "128mb")
    spark.conf.set("spark.sql.adaptive.skewJoin.enabled", "true")
    spark.conf.set("spark.sql.adaptive.skewJoin.skewedPartitionFactor", "5")
    spark.conf.set("spark.sql.adaptive.skewJoin.skewedPartitionThresholdInBytes", "256mb")
    logger.info("AQE configured with coalesce=%s", coalesce_partitions)


# ── PATTERN 5: Choose repartition vs coalesce ────────────────────────────────

def smart_repartition(df: DataFrame, target_partitions: int, repartition_col: str = None) -> DataFrame:
    """
    Use repartition (full shuffle) when increasing partitions or need even distribution.
    Use coalesce (no shuffle) when decreasing partitions before a write.
    Never coalesce to 1 partition on large data — it sends everything to one executor.
    """
    current = df.rdd.getNumPartitions()
    if target_partitions > current:
        if repartition_col:
            return df.repartition(target_partitions, col(repartition_col))
        return df.repartition(target_partitions)
    elif target_partitions < current:
        return df.coalesce(target_partitions)
    return df
