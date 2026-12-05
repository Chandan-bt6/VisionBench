from settings import GEMINI_API_KEY
import json
import re
import time
from pathlib import Path
from datetime import datetime, timezone

from google import genai
from google.genai import types

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_ROOT = PROJECT_DIR / "data" / "experiments" / "labeled_density_full"
QA_PATH = DATA_ROOT / "qa_dataset.json"
RESULTS_DIR = DATA_ROOT / "results"
RESULTS_PATH = RESULTS_DIR / "gemini_2_5_flash_labeled_full_thresholded_v2.json"

MODEL_NAME = "gemini-2.5-flash"
REQUEST_DELAY_SECONDS = 13
MAX_RETRIES = 4
client = genai.Client(api_key=GEMINI_API_KEY)

def normalize_answer(answer):
    if answer is None:
        return ""

    answer = str(answer).strip().lower()
    answer = re.sub(r"[.!?,;:]+$", "", answer)
    answer = re.sub(r"\s+", " ", answer)

    return answer


def save_results(results, total_questions):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "experiment": "labeled_object_count_thresholded_v2",
        "model": MODEL_NAME,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": total_questions,
        "completed_questions": len(results),
        "results": results
    }

    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=4, ensure_ascii=False)


def evaluate_model():
    if not QA_PATH.exists():
        raise FileNotFoundError(f"QA dataset not found: {QA_PATH}")

    with QA_PATH.open("r", encoding="utf-8") as f:
        qa_data = json.load(f)

    if not qa_data:
        raise ValueError("QA dataset is empty.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_by_id = {}

    if RESULTS_PATH.exists():
        with RESULTS_PATH.open("r", encoding="utf-8") as f:
            previous = json.load(f)

        for record in previous.get("results", []):
            if record.get("question_id"):
                results_by_id[record["question_id"]] = record
    total = len(qa_data)

    for index, item in enumerate(qa_data, start=1):
        qid = item["question_id"]

        if qid in results_by_id and not results_by_id[qid].get("error"):
            print(f"[{index}/{total}] Already completed: {qid}")
            continue

        image_path = (
            DATA_ROOT
            / f"objects_{item['object_count_condition']}"
            / "images"
            / item["image_file"]
        )

        record = {
            "question_id": qid,
            "image_id": item["image_id"],
            "object_count_condition": item["object_count_condition"],
            "replicate_index": item["replicate_index"],
            "category": item["category"],
            "question": item["question"],
            "expected_answer": str(item["answer"]),
            "predicted_answer": None,
            "is_correct": False,
            "error": None
        }

        print(
            f"\n[{index}/{total}] "
            f"[{item['object_count_condition']} objects] "
            f"{item['question']}"
        )

        try:
            if not image_path.exists():
                raise FileNotFoundError(image_path)

            image_bytes = image_path.read_bytes()

            prompt = (
                "You are evaluating a synthetic image containing geometric objects. "
                "Each object has a visible uppercase letter label, such as A, B, C. "
                "Use these visible labels to identify objects. "
                "Do not invent your own numbering system. "
                "Inspect the image carefully and answer using only visual evidence. "
                "For questions asking for an object's label, return only the letter. "
                "For color or shape questions, return only the color or shape. "
                "For yes/no questions, return only yes or no. "
                "For closest-pair questions, return the two letters. "
                "Give a short, direct answer without explanation.\n\n"
                f"Question: {item['question']}"
            )

            response = None

            for attempt in range(MAX_RETRIES):
                try:
                    response = client.models.generate_content(
                        model=MODEL_NAME,
                        contents=[
                            types.Part.from_bytes(
                                data=image_bytes,
                                mime_type="image/png"
                            ),
                            prompt
                        ],
                        config=types.GenerateContentConfig(
                            temperature=0
                        )
                    )
                    break

                except Exception as api_error:
                    message = str(api_error).lower()

                    is_rate_limit = (
                        "429" in message
                        or "resource_exhausted" in message
                        or ("rate" in message and "limit" in message)
                    )

                    if not is_rate_limit or attempt == MAX_RETRIES - 1:
                        raise

                    wait_seconds = min(60, 15 * (2 ** attempt))

                    print(
                        f"Rate limit detected. Waiting {wait_seconds}s..."
                    )

                    time.sleep(wait_seconds)

            prediction = (response.text or "").strip()

            record["predicted_answer"] = prediction
            record["is_correct"] = (
                normalize_answer(prediction)
                == normalize_answer(item["answer"])
            )

            print(
                "Result: CORRECT"
                if record["is_correct"]
                else f"Result: INCORRECT | Expected: {item['answer']} "
                     f"| Predicted: {prediction}"
            )

        except Exception as error:
            record["error"] = str(error)
            print(f"ERROR: {error}")

        results_by_id[qid] = record

        ordered_results = [
            results_by_id[q["question_id"]]
            for q in qa_data
            if q["question_id"] in results_by_id
        ]

        save_results(ordered_results, total)

        if index < total:
            time.sleep(REQUEST_DELAY_SECONDS)

    final_results = [
        results_by_id[q["question_id"]]
        for q in qa_data
        if q["question_id"] in results_by_id
    ]

    successful = [r for r in final_results if not r.get("error")]
    errors = [r for r in final_results if r.get("error")]

    correct = sum(r["is_correct"] for r in successful)

    accuracy = (
        correct / len(successful) * 100
        if successful else 0
    )

    print("\n========== LABELED FULL EVALUATION ==========")
    print(f"Model: {MODEL_NAME}")
    print(f"Questions: {total}")
    print(f"Completed responses: {len(successful)}")
    print(f"Errors: {len(errors)}")
    print(f"Exact-match accuracy: {correct}/{len(successful)} ({accuracy:.2f}%)")

    print("\nAccuracy by object-count condition:")

    for condition in (3, 5, 8):
        group = [
            r for r in successful
            if r["object_count_condition"] == condition
        ]

        group_correct = sum(r["is_correct"] for r in group)

        group_accuracy = (
            group_correct / len(group) * 100
            if group else 0
        )

        print(
            f"{condition} objects: "
            f"{group_correct}/{len(group)} ({group_accuracy:.2f}%)"
        )

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    evaluate_model()
