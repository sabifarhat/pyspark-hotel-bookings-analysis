# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # StayNest - Session 6 Assignment (PySpark Deep Dive)
# MAGIC Work through the 8 tasks below in order. Read the Assignment Questions PDF for the
# MAGIC full detail and acceptance criteria. Fill in each `# TODO` cell, run it, and keep the
# MAGIC output visible. Run on Databricks Free Edition (serverless).

# COMMAND ----------

# MAGIC %md
# MAGIC ## Section 0 - Setup (already done for you)
# MAGIC Upload `bookings.csv`, `hotels.csv`, `customers.csv` to a Volume, then set `BASE`
# MAGIC to that path and run this cell. Counts should be 12000 / 200 / 2000.

# COMMAND ----------

# Point BASE at YOUR Volume path
BASE = "/Volumes/workspace/default/staynest"

print(spark.version)

read_csv = lambda name: (spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(f"{BASE}/{name}.csv"))

bookings_df   = read_csv("bookings")
hotels_df     = read_csv("hotels")
customers_df  = read_csv("customers")

print(f"bookings: {bookings_df.count()}, "
      f"hotels: {hotels_df.count()}, "
      f"customers: {customers_df.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 1 - Read and inspect
# MAGIC Show the schema, a few sample rows, the row count, and summary stats for the
# MAGIC numeric columns of `bookings_df`.

# COMMAND ----------

# TODO: printSchema, show(5), count, describe(...)

# Show each column's name and data type (like DESCRIBE in SQL)
bookings_df.printSchema()

# Show the first 5 rows to see what the data looks like (like LIMIT 5)
bookings_df.show(5)

# Count all rows; an action, so Spark actually runs a job here (like COUNT(*))
print("Row count:", bookings_df.count())

# Count, mean, std dev, min, max for the numeric columns (IDs left out)
bookings_df.describe("nights", "amount").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 2 - Select and filter
# MAGIC From `bookings_df`, select a few useful columns and return the **completed**
# MAGIC bookings with `amount` over 10000 in the cities Goa or Mumbai. Use `col()`, combine
# MAGIC conditions with `&`, and use `.isin(...)`.

# COMMAND ----------

# TODO

# Import col() so we can refer to columns in conditions
from pyspark.sql.functions import col

# Keep only the columns we need (like SELECT booking_id, city, ... in SQL)
selected_df = bookings_df.select("booking_id", "customer_id", "city", "amount", "status")


# Keep rows that meet all 3 conditions; each condition in brackets, joined with &
high_value_df = selected_df.filter(
    (col("status") == "completed") &
    (col("amount") > 10000) &
    (col("city").isin("Goa", "Mumbai"))
)

# Show the result
high_value_df.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 3 - Derived columns
# MAGIC Add: `amount_with_gst` (amount plus 12% tax), a `value_tier`
# MAGIC (premium / standard / budget) using `when`/`otherwise`, and a `booking_month`
# MAGIC from `booking_date`.

# COMMAND ----------

# TODO - Add GST amount, value tier (tertile-based cut points) and booking month to each booking


# Import the tools: when = CASE WHEN, month = pull the month from a date, round = rounding
from pyspark.sql.functions import col, when, month, round as F_round

# Find the 33% and 67% amount cut points, to split bookings into 3 equal groups
low_cut, high_cut = bookings_df.approxQuantile("amount", [0.33, 0.67], 0.01)
print("Cut points:", low_cut, high_cut)

enriched_df = (bookings_df                                      # start from bookings_df
    # Amount plus 12% tax, rounded to 2 decimals
    .withColumn("amount_with_gst", F_round(col("amount") * 1.12, 2))
    # Tier based on the data's tertiles: top third premium, middle standard, bottom budget
    .withColumn("value_tier",
        when(col("amount") > high_cut, "premium")
        .when(col("amount") > low_cut, "standard")
        .otherwise("budget"))
    # Month number (1-12) from the booking date
    .withColumn("booking_month", month(col("booking_date")))
)

# Check the new columns next to the originals
enriched_df.select("booking_id", "amount", "amount_with_gst", "value_tier",
                   "booking_date", "booking_month").show(10)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 4 - Aggregations
# MAGIC For **completed** bookings, group by `city` and return: number of bookings, total
# MAGIC revenue, average amount, biggest booking, and the count of unique customers.
# MAGIC Order by revenue, highest first.

# COMMAND ----------

# Summarise completed bookings per city, ordered by revenue (highest first)
from pyspark.sql.functions import col, count, sum as F_sum, avg, max as F_max, countDistinct, round as F_round

city_revenue_df = (bookings_df
    # Only completed bookings count as revenue
    .filter(col("status") == "completed")
    # One group per city
    .groupBy("city")
    # Several calculations per city, each given a clear name with alias
    .agg(
        count("booking_id").alias("num_bookings"),
        F_round(F_sum("amount"), 2).alias("revenue"),
        F_round(avg("amount"), 2).alias("avg_amount"),
        F_max("amount").alias("biggest_booking"),
        countDistinct("customer_id").alias("unique_customers"),
    )
    # Highest revenue first
    .orderBy(col("revenue").desc())
)

display(city_revenue_df)


# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 5 - Joins
# MAGIC Inner-join bookings to hotels to enrich each booking. Do a left join too. Use
# MAGIC `left_anti` to check for orphaned bookings (expect 0). Then do a three-way join
# MAGIC with customers.

# COMMAND ----------

# Join bookings with hotels and customers; check for bookings with no matching hotel

# 1. Inner join: keep only bookings that have a matching hotel; adds hotel columns
inner_df = bookings_df.join(hotels_df, on="hotel_id", how="inner")
inner_df.select("booking_id", "hotel_id", "hotel_name", "category", "star_rating", "amount").show(5)

# 2. Left join: keep ALL bookings; hotel columns are empty (NULL) where no match
left_df = bookings_df.join(hotels_df, on="hotel_id", how="left")
print("Left join rows:", left_df.count())

# 3. Left anti join: bookings with NO matching hotel (orphans)
orphans_df = bookings_df.join(hotels_df, on="hotel_id", how="left_anti")
print("Orphaned bookings:", orphans_df.count())

# 4. Three-way join: bookings + hotels (on hotel_id) + customers (on customer_id)
full_df = (bookings_df
    .join(hotels_df, on="hotel_id", how="inner")
    .join(customers_df, on="customer_id", how="inner")
)

# All 3 tables have "city", so say which table each one comes from
full_df.select(
    "booking_id",
    bookings_df["city"].alias("booking_city"),
    "hotel_name",
    hotels_df["city"].alias("hotel_city"),
    "customer_name",
    customers_df["city"].alias("customer_city"),
    "amount",
).show(5)


# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 6 - Spark SQL + a window function
# MAGIC Register temp views and use `spark.sql` to get revenue by hotel `category` for
# MAGIC completed bookings. Then use a window function to rank the **top 3 hotels by
# MAGIC revenue within each city**.

# COMMAND ----------

# TODO: spark.sql(...) for revenue by category

# Register DataFrames as temp views so SQL can query them by name
bookings_df.createOrReplaceTempView("bookings")
hotels_df.createOrReplaceTempView("hotels")

# Revenue by hotel category for completed bookings, using Spark SQL
category_revenue_df = spark.sql("""
    SELECT h.category,
           COUNT(*)                AS num_bookings,
           ROUND(SUM(b.amount), 2) AS revenue
    FROM bookings b
    JOIN hotels h ON b.hotel_id = h.hotel_id
    WHERE b.status = 'completed'
    GROUP BY h.category
    ORDER BY revenue DESC
""")

category_revenue_df.show()


# COMMAND ----------

# TODO: window function for top 3 hotels per city


# Top 3 hotels by revenue within each city, using a window function
from pyspark.sql.window import Window
from pyspark.sql.functions import col, row_number, sum as F_sum, round as F_round

# Step 1: keep only completed bookings
completed_df = bookings_df.filter(col("status") == "completed")
completed_df.show(5)

# Step 2: remove city from hotels so the join doesn't create two city columns
hotels_no_city_df = hotels_df.drop("city")

# Step 3: join to add hotel details to each booking
joined_df = completed_df.join(hotels_no_city_df, on="hotel_id")
joined_df.show(5)

# Step 4: total revenue per hotel (one row per hotel)
hotel_revenue_df = (joined_df
    .groupBy("city", "hotel_id", "hotel_name")
    .agg(F_round(F_sum("amount"), 2).alias("revenue")))
hotel_revenue_df.show(5)

# Step 5: rank hotels within each city, highest revenue = 1
w = Window.partitionBy("city").orderBy(col("revenue").desc())
ranked_df = hotel_revenue_df.withColumn("rank_in_city", row_number().over(w))
ranked_df.show(5)

# Step 6: keep the top 3 per city and sort
top3_hotels_df = (ranked_df
    .filter(col("rank_in_city") <= 3)
    .orderBy("city", "rank_in_city"))
top3_hotels_df.show(30)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 7 - Write the result
# MAGIC Write your city-revenue result as **Parquet**, and also as a **Delta table** with
# MAGIC `saveAsTable`. Read the Delta table back to confirm.

# COMMAND ----------

# Save the city revenue result as Parquet files and as a Delta table, then read the table back

# Parquet: plain files in the volume
city_revenue_df.write.mode("overwrite").parquet(f"{BASE}/output/city_revenue_parquet")
print("Parquet written to", f"{BASE}/output/city_revenue_parquet")

# Delta table: a named table in the catalog
(city_revenue_df.write
    .mode("overwrite")
    .format("delta")
    .saveAsTable("workspace.default.staynest_city_revenue"))
print("Delta table saved")

# Read the Delta table back to confirm it exists
spark.table("workspace.default.staynest_city_revenue").show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Task 8 - One chained pipeline
# MAGIC In a single chain: keep completed bookings, join hotels, keep hotels with
# MAGIC `star_rating >= 4.0`, group by `city`, sum revenue, order descending, take the
# MAGIC top 5. End with one `.show()`.

# COMMAND ----------


# Top 5 cities by revenue from well-rated hotels (4.0+ stars), in one chain
from pyspark.sql.functions import col, sum as F_sum, round as F_round

(bookings_df
    .filter(col("status") == "completed")                    # completed bookings only
    .join(hotels_df.drop("city"), on="hotel_id")             # add hotel details; drop duplicate city
    .filter(col("star_rating") >= 4.0)                       # well-rated hotels only
    .groupBy("city")                                         # one row per city
    .agg(F_round(F_sum("amount"), 2).alias("revenue"))       # total revenue per city
    .orderBy(col("revenue").desc())                          # highest first
    .limit(5)                                                # top 5
    .show()                                                  # the single action
)