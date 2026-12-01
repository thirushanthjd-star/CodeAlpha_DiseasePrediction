
from src.diabetes_prediction import predict_diabetes


VALID_INPUT = {
    "preg": 2,
    "plas": 120,
    "pres": 70,
    "skin": 25,
    "insu": 80,
    "mass": 30.0,
    "pedi": 0.5,
    "age": 33,
}


def check_invalid_input(name, test_input):
    try:
        predict_diabetes(test_input)
    except (ValueError, TypeError) as error:
        print(f"PASS: {name} correctly rejected.")
        print(f"      {error}")
        return

    raise AssertionError(
        f"FAIL: {name} was incorrectly accepted."
    )


def main():
    print("\n========== DIABETES PREDICTION VERIFICATION ==========")

    # Test 1: Valid input
    result = predict_diabetes(VALID_INPUT)

    assert result["predicted_class"] in [0, 1]
    assert 0 <= result["class_probabilities"]["negative"] <= 1
    assert 0 <= result["class_probabilities"]["positive"] <= 1

    probability_sum = (
        result["class_probabilities"]["negative"]
        + result["class_probabilities"]["positive"]
    )

    assert abs(probability_sum - 1.0) < 0.0001

    print("\nPASS: Valid input generated a prediction.")
    print("Prediction:", result["prediction"])
    print("Probabilities:", result["class_probabilities"])

    # Test 2: Optional measurement missing
    optional_missing = VALID_INPUT.copy()
    optional_missing["insu"] = None

    result = predict_diabetes(optional_missing)

    assert result["predicted_class"] in [0, 1]

    print("\nPASS: Missing optional insulin measurement handled.")

    # Test 3: Required measurement missing
    required_missing = VALID_INPUT.copy()
    required_missing["age"] = None

    check_invalid_input(
        "Missing required age",
        required_missing,
    )

    # Test 4: Invalid age
    invalid_age = VALID_INPUT.copy()
    invalid_age["age"] = 18

    check_invalid_input(
        "Age below supported range",
        invalid_age,
    )

    # Test 5: Invalid pregnancy count
    invalid_preg = VALID_INPUT.copy()
    invalid_preg["preg"] = 2.5

    check_invalid_input(
        "Fractional pregnancy count",
        invalid_preg,
    )

    # Test 6: Non-numeric measurement
    invalid_glucose = VALID_INPUT.copy()
    invalid_glucose["plas"] = "abc"

    check_invalid_input(
        "Non-numeric glucose measurement",
        invalid_glucose,
    )

    # Test 7: Unexpected feature
    extra_feature = VALID_INPUT.copy()
    extra_feature["height"] = 170

    check_invalid_input(
        "Unexpected input feature",
        extra_feature,
    )

    # Test 8: Infinite measurement
    infinite_input = VALID_INPUT.copy()
    infinite_input["mass"] = float("inf")

    check_invalid_input(
        "Infinite BMI measurement",
        infinite_input,
    )

    print("\n========== ALL DIABETES PREDICTION TESTS PASSED ==========")


if __name__ == "__main__":
    main()
