import numpy as np

from iot_ids.features import PaperFeaturePipeline, augment_components
from iot_ids.synthetic import make_synthetic_iomt
from iot_ids.train import train_model


def test_nonlinear_augmentation_matches_paper() -> None:
    values = np.array([[1.0, 2.0]], dtype=np.float32)
    result = augment_components(values)
    np.testing.assert_allclose(result[0], [1.0, 2.0, 1.0, 4.0, np.sin(1.0), np.sin(2.0)])


def test_train_only_pipeline_produces_six_features() -> None:
    frame = make_synthetic_iomt(300, seed=7)
    train = frame.iloc[:200]
    test = frame.iloc[200:]
    pipeline = PaperFeaturePipeline()
    x_train, y_train = pipeline.fit_transform(train)
    x_test, y_test = pipeline.transform(test)
    assert x_train.shape == (200, 6)
    assert x_test.shape == (100, 6)
    assert y_train.shape == (200,)
    assert y_test.shape == (100,)


def test_unseen_or_missing_categories_do_not_break_transform() -> None:
    frame = make_synthetic_iomt(300, seed=11)
    train = frame.iloc[:200]
    test = frame.iloc[200:].drop(columns=["device.role"]).copy()
    test["protocol"] = "UNSEEN_PROTOCOL"
    pipeline = PaperFeaturePipeline()
    pipeline.fit_transform(train)

    transformed, labels = pipeline.transform(test)

    assert transformed.shape == (100, 6)
    assert labels.shape == (100,)
    assert np.isfinite(transformed).all()


def test_training_smoke_run_reports_expected_scope() -> None:
    metrics = train_model(make_synthetic_iomt(240, seed=19), epochs=2, seed=19)

    assert metrics["dataset"] == "synthetic non-clinical IoMT traffic"
    assert metrics["train_rows"] == 168
    assert metrics["test_rows"] == 72
    assert metrics["model_parameters"] == 289
