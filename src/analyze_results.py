
import json
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = (
    ROOT
    / "data"
    / "experiments"
    / "labeled_density_full"
    / "results"
)

INPUT_FILE = RESULTS_DIR / "gemini_2_5_flash_labeled_full_rescored.json"

SUMMARY_FILE = RESULTS_DIR / "analysis_summary.json"

OBJECT_COUNT_CHART = RESULTS_DIR / "accuracy_by_object_count.png"

CATEGORY_CHART = RESULTS_DIR / "accuracy_by_category.png"


# --------------------------------------------------
# LOAD RESULTS
# --------------------------------------------------

def load_results():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation results not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    return data


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

def calculate_metrics(results, group_key):

    groups = defaultdict(
        lambda: {
            "total_questions": 0,
            "completed_responses": 0,
            "correct": 0,
            "api_errors": 0
        }
    )

    for item in results:

        group = str(item[group_key])

        groups[group]["total_questions"] += 1

        # API failures are excluded from accuracy.
        if item.get("error") is not None:
            groups[group]["api_errors"] += 1
            continue

        groups[group]["completed_responses"] += 1

        if item.get("is_correct") is True:
            groups[group]["correct"] += 1

    summary = {}

    for group, values in sorted(groups.items()):

        completed = values["completed_responses"]
        correct = values["correct"]

        accuracy = (
            correct / completed * 100
            if completed > 0
            else None
        )

        summary[group] = {
            **values,
            "accuracy_percent": (
                round(accuracy, 2)
                if accuracy is not None
                else None
            )
        }

    return summary


# --------------------------------------------------
# GENERATE ACCURACY CHART
# --------------------------------------------------

def generate_chart(summary, title, xlabel, output_path):

    labels = list(summary.keys())

    accuracies = [
        summary[label]["accuracy_percent"]
        for label in labels
    ]

    plt.figure(figsize=(9, 5))

    bars = plt.bar(labels, accuracies)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Accuracy (%)")
    plt.ylim(0, 105)

    plt.xticks(rotation=20, ha="right")

    for bar, accuracy in zip(bars, accuracies):

        if accuracy is not None:
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{accuracy:.2f}%",
                ha="center"
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# --------------------------------------------------
# MAIN ANALYSIS
# --------------------------------------------------

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_results()
    results = data["results"]

    object_count_summary = calculate_metrics(
        results,
        "object_count_condition"
    )

    category_summary = calculate_metrics(
        results,
        "category"
    )

    total_questions = len(results)

    api_errors = sum(
        1 for item in results
        if item.get("error") is not None
    )

    completed = total_questions - api_errors

    correct = sum(
        1 for item in results
        if item.get("error") is None
        and item.get("is_correct") is True
    )

    overall_accuracy = (
        correct / completed * 100
        if completed > 0
        else None
    )

    summary = {
        "experiment": data["experiment"],
        "model": data["model"],
        "source_file": INPUT_FILE.name,
        "dataset_questions": data["total_questions"],
        "result_records": total_questions,
        "completed_responses": completed,
        "api_errors": api_errors,
        "correct_predictions": correct,
        "overall_accuracy_percent": (
            round(overall_accuracy, 2)
            if overall_accuracy is not None
            else None
        ),
        "accuracy_by_object_count": object_count_summary,
        "accuracy_by_category": category_summary,
        "evaluation_note": (
            "These results belong to the original 528-question "
            "experiment, not the revised 517-question dataset."
        )
    }

    # Save JSON summary.
    with SUMMARY_FILE.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    # Generate charts.
    generate_chart(
        object_count_summary,
        "VLM Accuracy by Object Count",
        "Number of Objects",
        OBJECT_COUNT_CHART
    )

    generate_chart(
        category_summary,
        "VLM Accuracy by Task Category",
        "Task Category",
        CATEGORY_CHART
    )

    # Print summary.
    print("\n========== EXPERIMENT ANALYSIS ==========")

    print(f"Model: {data['model']}")
    print(f"Total questions: {total_questions}")
    print(f"Completed responses: {completed}")
    print(f"API errors: {api_errors}")
    print(f"Correct predictions: {correct}")
    print(f"Overall accuracy: {overall_accuracy:.2f}%")

    print("\nAccuracy by object count:")

    for group, values in object_count_summary.items():
        print(
            f"{group} objects: "
            f"{values['correct']}/{values['completed_responses']} "
            f"({values['accuracy_percent']}%)"
        )

    print("\nAccuracy by category:")

    for group, values in category_summary.items():
        print(
            f"{group}: "
            f"{values['correct']}/{values['completed_responses']} "
            f"({values['accuracy_percent']}%)"
        )

    print("\nGenerated files:")
    print(SUMMARY_FILE)
    print(OBJECT_COUNT_CHART)
    print(CATEGORY_CHART)


if __name__ == "__main__":
    main()
