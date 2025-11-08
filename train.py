import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
# from google.cloud import aiplatform
from datetime import datetime
from zoneinfo import ZoneInfo
import joblib
from fetch_features import get_data, apply_changes
# References
# bucket_uri = gs://mlops-course-clean-vista-473214-i6
# git_url = https://github.com/IITMBSMLOps/ga_resources.git
# raw_data = https://raw.githubusercontent.com/IITMBSMLOps/ga_resources/refs/heads/week_1/data/raw/iris.csv
# v1_data = https://raw.githubusercontent.com/IITMBSMLOps/ga_resources/refs/heads/week_1/data/v1/data.csv
# v2_data = https://raw.githubusercontent.com/IITMBSMLOps/ga_resources/refs/heads/week_1/data/v2/data.csv

apply_changes()
data = get_data()
target = "species"

X = data[data.columns.drop(target).drop("event_timestamp")]
y = data.loc[:, target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, stratify = data['species'], random_state = 42)

X_train, X_eval, y_train, y_eval = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state = 302)

model = DecisionTreeClassifier(max_depth = 3, random_state = 1)
model.fit(X_train[sorted(X_train)], y_train)
prediction_test=model.predict(X_test[sorted(X_test)])
prediction_eval=model.predict(X_eval[sorted(X_test)])
model_timestamped_name = f"iris_classifier_artifacts_{datetime.now(tz=ZoneInfo('Asia/Kolkata')).strftime('%Y-%m-%dT%H-%M-%S')}"

print(f"accuracy_score = {accuracy_score(prediction_test,y_test)}")
print(f"inference_score = {accuracy_score(prediction_eval,y_eval)}")

joblib.dump(model, f"models/model.joblib")

print(X_train.columns)
