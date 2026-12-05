from settings import GEMINI_API_KEY
import json
import re
import time
from pathlib import Path
from datetime import datetime, timezone

from google import genai
from google.genai import types

# This file should be saved as src/evaluate_density.py
PROJECT_DIR = Path(__file__).resolve().parent.parent
QA_PATH = PROJECT_DIR / "data" / "experiments" / "density" / "qa_dataset.json"
RESULTS_DIR = PROJECT_DIR / "data" / "experiments" / "density" / "results"
RESULTS_PATH = RESULTS_DIR / "gemini_2_5_flash_density_pilot.json"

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
        "experiment": "object_density_v1_pilot",
        "model": MODEL_NAME,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": total_questions,
        "completed_questions": len(results),
        "results": results,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)


def evaluate_model():

    if not QA_PATH.exists():
        raise FileNotFoundError(
            f"Density QA dataset not found: {QA_PATH}\n"
            "Make sure you copied the 53-question pilot dataset into "
            "data/experiments/density/qa_dataset.json."
        )

    with open(QA_PATH, "r", encoding="utf-8") as file:
        qa_data = json.load(file)

    if not qa_data:
        raise ValueError("QA dataset is empty.")

    # Resume completed questions from this experiment's result file.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_by_id = {}
    if RESULTS_PATH.exists():
        with open(RESULTS_PATH, "r", encoding="utf-8") as file:
            previous = json.load(file)
        for record in previous.get("results", []):
            if record.get("question_id"):
                results_by_id[record["question_id"]] = record

    total = len(qa_data)

    for index, item in enumerate(qa_data, start=1):
        qid = item["question_id"]
        if qid in results_by_id and not results_by_id[qid].get("error"):
            print(f"\n[{index}/{total}] Already completed: {qid} — skipping")
            continue

        image_path = PROJECT_DIR / item["image_path"]
        record = {
            "question_id": qid,
            "image_id": item.get("image_id"),
            "object_count_condition": item.get("object_count_condition"),
            "replicate_index": item.get("replicate_index"),
            "category": item["category"],
            "difficulty": item.get("difficulty"),
            "question": item["question"],
            "expected_answer": str(item["answer"]),
            "predicted_answer": None,
            "is_correct": False,
            "error": None,
        }

        print(
            f"\n[{index}/{total}] "
            f"[{item.get('object_count_condition')} objects] {item['question']}"
        )

        try:
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")

            image_bytes = image_path.read_bytes()
            prompt = (
                "Answer the question using only the supplied image. "
                "Give a short, direct answer. Do not explain your reasoning.\n\n"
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
                                mime_type="image/png",
                            ),
                            prompt,
                        ],
                        config=types.GenerateContentConfig(temperature=0),
                    )
                    break
                except Exception as api_error:
                    message = str(api_error).lower()
                    is_rate_limit = (
                        "429" in message
                        or "resource_exhausted" in message
                        or "rate" in message and "limit" in message
                    )
                    if not is_rate_limit or attempt == MAX_RETRIES - 1:
                        raise
                    wait_seconds = min(60, 15 * (2 ** attempt))
                    print(
                        f"Rate limit detected. Waiting {wait_seconds}s "
                        f"(retry {attempt + 1}/{MAX_RETRIES - 1})..."
                    )
                    time.sleep(wait_seconds)

            prediction = (response.text or "").strip()
            record["predicted_answer"] = prediction
            record["is_correct"] = (
                normalize_answer(prediction)
                == normalize_answer(item["answer"])
            )

            if record["is_correct"]:
                print("Result: CORRECT")
            else:
                print(
                    f"Result: INCORRECT | Expected: {item['answer']} "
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

        # Respect the previously observed free-tier request limit.
        if index < total:
            time.sleep(REQUEST_DELAY_SECONDS)

    final_results = [
        results_by_id[q["question_id"]]
        for q in qa_data
        if q["question_id"] in results_by_id
    ]

    print("\n========== DENSITY PILOT EVALUATION ==========")
    print(f"Model: {MODEL_NAME}")
    print(f"Questions in dataset: {total}")

    successful = [r for r in final_results if not r.get("error")]
    errors = [r for r in final_results if r.get("error")]
    correct = sum(r["is_correct"] for r in successful)
    accuracy = (correct / len(successful) * 100) if successful else 0

    print(f"Completed API responses: {len(successful)}")
    print(f"Errors: {len(errors)}")
    print(f"Exact-match correct: {correct}/{len(successful)}")
    print(f"Exact-match accuracy: {accuracy:.2f}%")

    print("\nAccuracy by object-count condition:")
    for condition in (3, 5, 8):
        group = [
            r for r in successful
            if r.get("object_count_condition") == condition
        ]
        group_correct = sum(r["is_correct"] for r in group)
        group_accuracy = (
            group_correct / len(group) * 100 if group else 0
        )
        print(
            f"{condition} objects: {group_correct}/{len(group)} "
            f"({group_accuracy:.2f}%)"
        )

    print("\nAccuracy by condition and category:")
    categories = sorted({r["category"] for r in successful})
    for condition in (3, 5, 8):
        print(f"\n{condition} objects:")
        for category in categories:
            group = [
                r for r in successful
                if r.get("object_count_condition") == condition
                and r["category"] == category
            ]
            if not group:
                continue
            group_correct = sum(r["is_correct"] for r in group)
            group_accuracy = group_correct / len(group) * 100
            print(
                f"  {category}: {group_correct}/{len(group)} "
                f"({group_accuracy:.2f}%)"
            )

    print(f"\nDetailed results saved to: {RESULTS_PATH}")
    if errors:
        print("Some questions have errors. Fix the cause and rerun to retry them.")


if __name__ == "__main__":
    evaluate_model()
