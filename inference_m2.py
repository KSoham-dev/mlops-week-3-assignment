from fetch_features import materialize
from fetch_features import IrisClassifier

materialize()

drivers = [1001, 1002, 1003]
model = IrisClassifier()
prediction = model.predict_online(drivers)
print(prediction)