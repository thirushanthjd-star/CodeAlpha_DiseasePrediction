
from src.breast_cancer_prediction import (
    ALL_FEATURES,
    predict_breast_cancer,
    validate_input,
)


def verify_breast_cancer_prediction():

    print("\n========== BREAST CANCER PREDICTION VERIFICATION ==========")

    # A real record from the dataset is used as a test input.
    # This is only a software verification example.

    import pandas as pd
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]

    dataset_file = (
        project_root
        / "data"
        / "processed"
        / "breast_cancer"
        / "breast_cancer_test.csv"
    )

    test_df = pd.read_csv(dataset_file)

    valid_input = (
        test_df[ALL_FEATURES]
        .iloc[0]
        .to_dict()
    )

    print("\n1. Valid input test:")

    result = predict_breast_cancer(valid_input)

    print("Prediction:", result["prediction_label"])
    print("Probabilities:", result["probabilities"])
    print("Model:", result["model_name"])

    assert result["prediction"] in [0, 1]

    print("\n2. Missing feature test:")

    invalid_input = valid_input.copy()
    invalid_input.pop(ALL_FEATURES[0])

    try:
        validate_input(invalid_input)
        raise AssertionError("Missing feature was accepted.")
    except ValueError as error:
        print("Passed:", error)

    print("\n3. Unexpected feature test:")

    invalid_input = valid_input.copy()
    invalid_input["unexpected_feature"] = 10

    try:
        validate_input(invalid_input)
        raise AssertionError("Unexpected feature was accepted.")
    except ValueError as error:
        print("Passed:", error)

    print("\n4. Non-numeric value test:")

    invalid_input = valid_input.copy()
    invalid_input[ALL_FEATURES[0]] = "invalid"

    try:
        validate_input(invalid_input)
        raise AssertionError("Non-numeric value was accepted.")
    except ValueError as error:
        print("Passed:", error)

    print("\n5. Negative value test:")

    invalid_input = valid_input.copy()
    invalid_input[ALL_FEATURES[0]] = -1

    try:
        validate_input(invalid_input)
        raise AssertionError("Negative value was accepted.")
    except ValueError as error:
        print("Passed:", error)

    print("\n6. Infinite value test:")

    invalid_input = valid_input.copy()
    invalid_input[ALL_FEATURES[0]] = float("inf")

    try:
        validate_input(invalid_input)
        raise AssertionError("Infinite value was accepted.")
    except ValueError as error:
        print("Passed:", error)

    print("\n7. NaN value test:")

    invalid_input = valid_input.copy()
    invalid_input[ALL_FEATURES[0]] = float("nan")

    try:
        validate_input(invalid_input)
        raise AssertionError("NaN value was accepted.")
    except ValueError as error:
        print("Passed:", error)

    print("\n========== ALL VERIFICATION TESTS COMPLETED ==========")


if __name__ == "__main__":
    verify_breast_cancer_prediction()
