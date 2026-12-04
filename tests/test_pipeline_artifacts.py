from src.train_pipeline import run_pipeline


def test_pipeline_returns_model_when_requested():

    results = run_pipeline(
        test_size=0.2,
        seed=42,
        return_artifacts=True
    )

    assert "model" in results
    assert "input_example" in results

    model = results["model"]
    sample = results["input_example"]

    predictions = model.predict(sample)

    assert len(predictions) == 5

def test_pipeline_does_not_return_artifacts_by_default():

    results = run_pipeline(
        test_size=0.2,
        seed=42
    )

    assert "model" not in results
    assert "input_example" not in results

    assert "accuracy" in results