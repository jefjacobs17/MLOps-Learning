from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd

from experiments import save_iris_model


def test_mlflow_logs_model_and_metrics(monkeypatch):

    # 1. Create a fake model with predetermined predictions
    fake_model = Mock()
    fake_model.predict.return_value = np.array([0, 1, 2])

    # 2. Create sample data
    sample = pd.DataFrame({
        "measurement": [1.0, 2.0, 3.0]
    })

    # 3. Create a fake result from run_pipeline()
    fake_results = {
        "accuracy": 0.9,
        "train_rows": 120,
        "test_rows": 30,
        "model": fake_model,
        "input_example": sample
    }

    fake_pipeline = Mock(return_value=fake_results)

    # 4. Create a fake MLflow service
    fake_mlflow = MagicMock()

    fake_mlflow.start_run.return_value.__enter__.return_value.info.run_id = (
        "test-run"
    )

    fake_mlflow.sklearn.log_model.return_value.model_uri = (
        "models:/test-model"
    )

    fake_mlflow.sklearn.load_model.return_value = fake_model

    # 5. Replace real dependencies with fakes
    monkeypatch.setattr(
        save_iris_model,
        "run_pipeline",
        fake_pipeline
    )

    monkeypatch.setattr(
        save_iris_model,
        "mlflow",
        fake_mlflow
    )

    monkeypatch.setattr(
        save_iris_model,
        "infer_signature",
        Mock(return_value="test-signature")
    )

    # 6. Execute the real application logic
    save_iris_model.main(["--test-size", "0.3", "--seed", "123"])

    # 7. Verify interactions
    fake_pipeline.assert_called_once_with(
        test_size=0.3,
        seed=123,
        return_artifacts=True
    )

    fake_mlflow.log_param.assert_any_call("test_size", 0.3)
    fake_mlflow.log_param.assert_any_call("seed", 123)

    fake_mlflow.log_metric.assert_called_once_with(
        "accuracy", 0.9
    )

    fake_mlflow.sklearn.log_model.assert_called_once()

    logged_model = fake_mlflow.sklearn.log_model.call_args.kwargs["sk_model"]

    assert logged_model is fake_model

    fake_mlflow.sklearn.load_model.assert_called_once_with(
        "models:/test-model"
    )