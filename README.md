# VisionBench: Synthetic Visual Reasoning Benchmark

VisionBench is a synthetic multimodal AI evaluation pipeline for testing how Vision-Language Models (VLMs) answer visual questions about objects, attributes, text, and spatial relationships.

The project generates synthetic images with metadata-based ground truth, builds question-answer datasets, evaluates model predictions, and analyzes errors.

## Research Question

How does increasing the number of objects in a visual scene relate to VLM performance across visual recognition and spatial reasoning tasks?

## Benchmark Design

The labeled full experiment contains:

- **30 synthetic images**: 10 images per object-count condition.
- **Object-count conditions**: 3, 5, and 8 objects.
- **Image resolution**: 500 × 500 pixels.
- **Five question categories**:
  - Counting
  - OCR (text recognition)
  - Color recognition
  - Shape recognition
  - Spatial reasoning

Each image has corresponding JSON metadata used to generate ground-truth answers.

## Project Structure

```text
Hackathon Project/
├── config/
├── data/
│   ├── images/
│   ├── metadata/
│   ├── qa_dataset.json
│   ├── results/
│   └── experiments/
│       ├── density/
│       ├── density_full/
│       ├── labeled_density/
│       └── labeled_density_full/
├── src/
│   ├── generate_data.py
│   ├── generate_qa.py
│   ├── generate_labeled_density.py
│   ├── generate_labeled_qa.py
│   ├── evaluate.py
│   ├── evaluate_labeled.py
│   ├── score_labeled_results.py
│   ├── analyze_results.py
│   ├── failure_analysis.py
│   └── ...
├── inspect_coordinates.py
├── requirements.txt
└── README.md
```

## Setup

Python 3.10 or later is recommended.

1. Clone the repository and enter the project directory.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root:

```text
GEMINI_API_KEY=your_api_key_here
```

The `.env` file is excluded from version control. Keep API credentials private.

## Running the Pipeline

### Generate the original synthetic dataset

```bash
python src/generate_data.py
python src/generate_qa.py
```

### Evaluate the original dataset

```bash
python src/evaluate.py
```

This script reads `data/qa_dataset.json`, sends image-question requests to Gemini 2.5 Flash, and writes results to `data/results/gemini_2_5_flash_results.json`.

### Run the labeled experiment

The labeled full experiment uses its own images, metadata, and QA dataset.

```bash
python src/evaluate_labeled.py
```

This script reads:

`data/experiments/labeled_density_full/qa_dataset.json`

It writes model responses to:

`data/experiments/labeled_density_full/results/gemini_2_5_flash_labeled_full_thresholded_v2.json`

The script supports resuming completed questions. It makes real Gemini API requests and may incur API usage or quota limits.

### Score the historical labeled evaluation

```bash
python src/score_labeled_results.py
```

This is an offline scoring step. It uses the historical 528-question backup dataset and existing Gemini results to perform semantic rescoring. It does not run a new model evaluation.

## Historical Evaluation Results

A historical labeled full experiment produced the following results:

| Metric | Result |
|---|---:|
| Questions attempted | 528 |
| Successful model responses | 507 |
| API errors | 21 |
| Correct successful responses | 488 |
| Accuracy on successful responses | 96.25% |

Category-wise accuracy:

| Category | Accuracy |
|---|---:|
| Counting | 100.00% |
| OCR | 100.00% |
| Color recognition | 100.00% |
| Shape recognition | 100.00% |
| Spatial reasoning | 86.62% |

Accuracy by object-count condition:

| Objects | Accuracy |
|---|---:|
| 3 | 97.67% |
| 5 | 95.00% |
| 8 | 96.33% |

**Interpretation:** Spatial reasoning was the weakest category in this historical evaluation. Accuracy did not decrease monotonically as object count increased.

These results describe one historical experiment with Gemini 2.5 Flash. They should not be interpreted as proof of general VLM performance.

## Dataset Validation and Evaluation Status

The revised labeled QA dataset contains **517 questions across 30 images**. Its answers passed consistency checks against the generated metadata, with zero validation errors.

### Dataset revision

The initial labeled dataset contained 528 questions. After applying minimum coordinate-separation thresholds to reduce ambiguous spatial reasoning questions, 11 questions were removed, resulting in 517 questions.

- Initial dataset: 528 questions
- Revised dataset: 517 questions
- Removed questions: 11
- Added questions: 0
- All removed questions belonged to spatial reasoning.

The generator uses the following heuristic thresholds:

- `MIN_EXTREME_GAP = 5.0` pixels for extreme-position questions.
- `MIN_CLOSEST_PAIR_GAP = 5.0` pixels for closest-pair questions.

These thresholds are intended to reduce ambiguous questions. They are heuristic design choices and have not yet been independently validated as perceptual ambiguity boundaries.

The revised dataset was reproduced exactly by the current generation pipeline, and a content-based comparison confirmed the 11 removals and zero additions.

### Evaluation status

The full model evaluation of the revised 517-question dataset is pending. The historical 528-question results reported above belong to the original dataset and must not be interpreted as results from the revised dataset.

## Limitations

- Images are synthetically generated and may not represent the complexity of real-world scenes.
- The benchmark currently evaluates one VLM model.
- The dataset is relatively small, with 10 images per object-count condition.
- Questions from the same image are related and should not be treated as fully independent observations.
- The experiment varies object count; it does not directly measure visual density.
- Labeled images may influence object identification and question answering.
- Results from a single model and synthetic dataset cannot establish broad conclusions about all VLMs.

## Technologies

- Python
- Google Gemini API
- Pillow
- Matplotlib
- JSON-based metadata and evaluation datasets

Never commit `.env` files, API keys, or private credentials. Use environment variables for API authentication.
