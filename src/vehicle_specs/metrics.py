"""Low-cardinality Prometheus metrics for the shared query service."""

from prometheus_client import Counter, Gauge, Histogram

QUERIES = Counter("vehicle_spec_queries", "Completed queries", ["status"])
QUERY_SECONDS = Histogram(
    "vehicle_spec_query_seconds",
    "Query duration in seconds",
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 45, 90, 180, 360),
)
IN_FLIGHT = Gauge("vehicle_spec_queries_in_flight", "Queries currently running")
VALIDATION = Counter(
    "vehicle_spec_validation", "Query evidence validation outcomes", ["outcome"]
)
