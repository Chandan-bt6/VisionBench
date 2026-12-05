from settings import GEMINI_API_KEY
import json
import re
import time
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone


from google import genai
from google.genai import types

PROJECT_DIR = Path(__file__).resolve().parent.parent
QA_PATH = PROJECT_DIR / "data" / "qa_dataset.json"
RESULTS_DIR = PROJECT_DIR / "data" / "results"
RESULTS_PATH = RESULTS_DIR / "gemini_2_5_flash_results.json"

MODEL_NAME = "gemini-2.5-flash"
client = genai.Client(api_key=GEMINI_API_KEY)

def normalize_answer(answer):
    """Basic normalization; deliberately avoids fuzzy matching."""
    if answer is None:
        return ""
    answer = str(answer).strip().lower()
    answer = re.sub(r"[.!?,;:]+$", "", answer)
    answer = re.sub(r"\s+", " ", answer)
    return answer


def evaluate_model():
    with open(QA_PATH, "r", encoding="utf-8") as file:
        qa_data = json.load(file)

    if not qa_data:
        raise ValueError("QA dataset is empty.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    category_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    correct_count = 0

    for index, item in enumerate(qa_data, start=1):
        image_path = PROJECT_DIR / item["image_path"]

        record = {
            "question_id": item["question_id"],
            "image_id": item["image_id"],
            "category": item["category"],
            "question": item["question"],
            "expected_answer": str(item["answer"]),
            "predicted_answer": None,
            "is_correct": False,
            "error": None,
        }

        print(f"\n[{index}/{len(qa_data)}] {item['question']}")

        try:
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")

            image_bytes = image_path.read_bytes()

            prompt = (
                "Answer the question using only the supplied image. "
                "Give a short, direct answer. Do not explain your reasoning.\n\n"
                f"Question: {item['question']}"
            )

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=[
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type="image/png"
                    ),
                    prompt,
                ],
                config=types.GenerateContentConfig(temperature=0),
            )

            prediction = response.text or ""
            record["predicted_answer"] = prediction.strip()

            is_correct = (
                normalize_answer(prediction)
                == normalize_answer(item["answer"])
            )

            record["is_correct"] = is_correct

            if is_correct:
                correct_count += 1
                print("Result: CORRECT")
            else:
                print(f"Result: INCORRECT | Expected: {item['answer']}")

        except Exception as error:
            record["error"] = str(error)
            print(f"ERROR: {error}")

        category = item["category"]
        category_stats[category]["total"] += 1

        if record["is_correct"]:
            category_stats[category]["correct"] += 1

        results.append(record)

        # Small pause between API requests.
        time.sleep(13)

        # Save progress after every question, so results survive interruptions.
        output = {
            "model": MODEL_NAME,
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "total_questions": len(qa_data),
            "completed_questions": len(results),
            "results": results,
        }

        with open(RESULTS_PATH, "w", encoding="utf-8") as file:
            json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Model: {MODEL_NAME}")
    print(f"Total questions: {len(qa_data)}")
    print(f"Correct: {correct_count}")

    accuracy = (correct_count / len(qa_data)) * 100
    print(f"Accuracy: {accuracy:.2f}%")

    print("\nCategory-wise accuracy:")

    for category, stats in sorted(category_stats.items()):
        total = stats["total"]
        correct = stats["correct"]
        category_accuracy = (correct / total) * 100 if total else 0

        print(
            f"{category}: {correct}/{total} "
            f"({category_accuracy:.2f}%)"
        )

    print(f"\nDetailed results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    evaluate_model()
