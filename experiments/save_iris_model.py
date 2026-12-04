import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature
from src.train_pipeline import run_pipeline

def main():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("iris-week3-learning")

    
    with mlflow.start_run(run_name="iris-save-load") as run:

        results = run_pipeline(
        test_size=0.2,
        seed=42,
        return_artifacts=True
        )

        model = results["model"]
        sample = results["input_example"]
        accuracy = results["accuracy"]       
    

        # Track configuration and performance
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("seed", 42)
        mlflow.log_metric("accuracy", float(accuracy))

        # Prepare a sample for testing the saved model
        predictions_before = model.predict(sample)

        # Save the fitted model to MLflow
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="iris-classifier",
            signature=infer_signature(
                sample,
                predictions_before
            ),
            input_example=sample
        )

        # Load the saved model
        loaded_model = mlflow.sklearn.load_model(
            model_info.model_uri
        )

        # Compare predictions
        predictions_after = loaded_model.predict(sample)

        assert (predictions_before == predictions_after).all()

        print("Run ID:", run.info.run_id)
        print("Model URI:", model_info.model_uri)
        print("Accuracy:", accuracy)
        print("Saved model predictions match!")


if __name__ == "__main__":
    main()