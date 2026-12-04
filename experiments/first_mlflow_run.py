import mlflow

# Connect to the local tracking server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Create or select an experiment
mlflow.set_experiment("iris-week3-learning")

# Start recording a run
with mlflow.start_run(run_name="installation-check") as run:

    # Record a parameter
    mlflow.log_param("exercise", "week3-day1")

    # Record a demonstration metric
    mlflow.log_metric("setup_success", 1.0)

    print("Run ID:", run.info.run_id)

print("MLflow tracking completed")