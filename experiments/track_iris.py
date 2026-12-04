import mlflow
from src.train_pipeline import parse_args, run_pipeline

def main():
    args = parse_args()

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("iris-week3-learning")

    with mlflow.start_run(run_name="iris-training") as run:

        # Record the configuration
        mlflow.log_param("test_size", args.test_size)
        mlflow.log_param("seed", args.seed)

        # Run our existing ML pipeline
        results = run_pipeline(
            test_size=args.test_size,
            seed=args.seed
        )

        # Record the actual model accuracy
        mlflow.log_metric("accuracy", results["accuracy"])

        print("Run ID:", run.info.run_id)
        print("Accuracy:", results["accuracy"])


if __name__ == "__main__":
    main()