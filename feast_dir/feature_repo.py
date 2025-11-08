from datetime import timedelta
import pandas as pd
from feast.types import Float32
from feast import (
    Entity,
    FeatureView,
    FileSource,
    Field,
    ValueType,
    PushSource
)

iris = Entity(name="iris", join_keys=["iris_id"])
iris_source = FileSource(
    path="raw_data/iris_data_adapted_for_feast.parquet",
    timestamp_field="event_timestamp",
)

iris_push_source = PushSource(
    name="iris_data_push_source",
    batch_source=iris_source,   
)

iris_fv = FeatureView(
    name="iris_data",
    entities=[iris],
    ttl=timedelta(days=1),
    schema = [
        Field(name="sepal_length", dtype=Float32),
        Field(name="sepal_width", dtype=Float32),
        Field(name="petal_length", dtype=Float32),
        Field(name="petal_width", dtype=Float32)
    ],
    source = iris_push_source
)