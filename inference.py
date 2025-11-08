from fetch_features import push_new_data
from fetch_features import IrisClassifier


data = {
    "iris_id": [104],
    "sepal_length": [5.3],
    "sepal_width": [3.8],
    "petal_length": [1.4],
    "petal_width": [0.3],
    "event_timestamp": ["2025-10-12T15:30:00"]
}

push_new_data(data)


drivers = [104]
model = IrisClassifier()
prediction = model.predict_online(drivers)
print(prediction)