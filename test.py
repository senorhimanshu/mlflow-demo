import mlflow

print(mlflow.__version__)
mlflow.set_tracking_uri('http://localhost:5000')
print(mlflow.get_tracking_uri())
