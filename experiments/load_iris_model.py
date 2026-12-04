import argparse
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris

# Load the saved model and generate predictions
def parse_args(argv=None):

    parser = argparse.ArgumentParser(
        description="Load a saved Iris model and generate predictions"
    )

    parser.add_argument(
        "--model-uri",
        type=str,
        required=True,
        help="URI of the saved MLflow model"
    )

    return parser.parse_args(argv)


def main():

    # Retrieve command-line arguments
    args = parse_args()

    # Connect to MLflow
    mlflow.set_tracking_uri("http://127.0.0.1:5000")

    # Load the saved model
    model = mlflow.sklearn.load_model(args.model_uri)

    # Load sample observations
    iris = load_iris(as_frame=True)
    sample = iris.data.iloc[[0, 50, 100]]
    actual = iris.target.iloc[[0, 50, 100]]

    # Generate predictions
    predictions = model.predict(sample)

    # Display results
    print("Model URI:", args.model_uri)
    print("Sample observations:")
    print(sample)
    print("Predictions:", predictions)


if __name__ == "__main__":
    main()