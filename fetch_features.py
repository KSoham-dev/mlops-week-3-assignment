import feast
from joblib import dump
import pandas as pd
from sklearn.linear_model import LogisticRegression
from joblib import load
from bash import bash

fs = feast.FeatureStore(repo_path="./feast_dir/")

def apply_changes():
    print(bash("cd feast_dir && feast apply"))

def get_data():
    iris = pd.read_csv("iris_entity.csv")
    iris["event_timestamp"] = pd.to_datetime(iris["event_timestamp"])
    
    training_df = fs.get_historical_features(
        entity_df=iris,
        features=[
            "iris_data:sepal_length",
            "iris_data:sepal_width",
            "iris_data:petal_length",
            "iris_data:petal_width"
        ],
    ).to_df()
    
    return training_df

def materialize():
    print(bash("cd feast_dir && feast materialize 2025-09-17T10:40:17 2025-09-25T10:40:17"))

def push_new_data(new_data):
    new_df = pd.DataFrame.from_dict(new_data)
    new_df['event_timestamp'] = pd.to_datetime(new_df['event_timestamp'])
    fs.push("iris_data_push_source",new_df)

class IrisClassifier:
    def __init__(self):
        self.model = load("./models/model.joblib")
        self.fs = feast.FeatureStore(repo_path="./feast_dir")

    def predict_online(self, iris_ids):
        iris_features = self.fs.get_online_features(
            entity_rows=[{"iris_id": iris_id} for iris_id in iris_ids],
            features=[
                "iris_data:sepal_length",
                "iris_data:sepal_width",
                "iris_data:petal_length",
                "iris_data:petal_width"
            ],
        )
        df = pd.DataFrame.from_dict(iris_features.to_dict())
        df["prediction"] = self.model.predict(df[sorted(df)])
        # return df["prediction"].to_list()
        return df
    
    

