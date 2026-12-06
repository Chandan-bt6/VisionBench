# Statistical Analysis of Gemini 2.5 Flash on VisionBench

## 1. Experiment Overview

This analysis examines Gemini 2.5 Flash performance on the historical VisionBench evaluation containing 528 question attempts across 30 synthetic images. Images were divided into three object-count conditions: 3, 5, and 8 objects, with 10 images per condition.

The analysis uses semantic scoring results from the historical 528-question evaluation. It does not use the revised 517-question dataset.

## 2. Overall Performance

- Total question attempts: 528
- Successful responses: 507
- API errors: 21
- Correct successful responses: 488
- Overall semantic accuracy among successful responses: 96.25%

API errors are excluded from the accuracy denominator and reported separately.

## 3. Category-Level Performance

| Category | Correct | Successful | Accuracy |
|---|---:|---:|---:|
| Counting | 30 | 30 | 100.00% |
| OCR | 30 | 30 | 100.00% |
| Color recognition | 151 | 151 | 100.00% |
| Shape recognition | 154 | 154 | 100.00% |
| Spatial reasoning | 123 | 142 | 86.62% |

All 19 incorrect successful responses occurred in spatial reasoning.

## 4. Spatial Accuracy by Object Count

| Object count | Correct | Successful | Accuracy |
|---|---:|---:|---:|
| 3 | 46 | 49 | 93.88% |
| 5 | 41 | 49 | 83.67% |
| 8 | 36 | 44 | 81.82% |

Question-level 95% Wilson confidence intervals:

- 3 objects: 83.48%–97.90%
- 5 objects: 70.96%–91.49%
- 8 objects: 68.04%–90.49%

These intervals do not account for dependence between questions originating from the same image.

## 5. Image-Level Analysis

Images with incomplete API responses were excluded from the complete-image comparison.

| Object count | Complete images | Mean image accuracy |
|---|---:|---:|
| 3 | 9 | 93.33% |
| 5 | 9 | 82.22% |
| 8 | 9 | 82.96% |

One image per condition was excluded because it had incomplete API responses.

Image-level bootstrap 95% confidence intervals:

- 3 objects: 86.67%–100.00%
- 5 objects: 71.11%–93.33%
- 8 objects: 74.07%–91.85%

The bootstrap resampled complete images, rather than individual questions, to better account for within-image dependence.

## 6. Pairwise Image-Level Comparisons

Differences are calculated as the first condition's mean accuracy minus the second condition's mean accuracy.

| Comparison | Observed difference | 95% bootstrap CI |
|---|---:|---:|
| 3 vs 5 objects | +11.11 percentage points | −2.22 to +24.44 |
| 3 vs 8 objects | +10.37 percentage points | −0.74 to +21.48 |
| 5 vs 8 objects | −0.74 percentage points | −15.56 to +13.33 |

All three confidence intervals include zero. Therefore, these comparisons do not establish statistically clear differences between object-count conditions.

## 7. API Reliability

| Object count | Attempts | Successful | API errors | Response coverage |
|---|---:|---:|---:|---:|
| 3 | 50 | 49 | 1 | 98.00% |
| 5 | 50 | 49 | 1 | 98.00% |
| 8 | 48 | 44 | 4 | 91.67% |

API errors are availability failures, not incorrect model answers.

## 8. Interpretation

The results show descriptively lower spatial-reasoning accuracy in the 5- and 8-object conditions compared with the 3-object condition.

However, the 5- and 8-object image-level accuracies are very similar. All pairwise image-level bootstrap confidence intervals include zero.

Consequently, the current experiment does not establish a statistically reliable relationship between increasing object count and decreasing spatial-reasoning accuracy.

The strongest observed weakness is spatial reasoning, which accounts for all 19 incorrect successful responses in the historical evaluation.

## 9. Limitations

1. Only 10 images were generated per object-count condition.
2. Only nine complete images per condition were available for image-level comparisons.
3. Multiple questions originate from the same image and are not independent observations.
4. Only Gemini 2.5 Flash was evaluated.
5. The benchmark uses synthetic images rather than real-world scenes.
6. API errors reduced response coverage, particularly in the 8-object condition.
7. Object count was varied, but visual density was not independently measured.
8. Some spatial questions may be geometrically ambiguous or sensitive to small coordinate differences.
9. The historical 528-question evaluation and revised 517-question dataset must remain clearly distinguished.

## 10. Conclusion

VisionBench identified a clear performance gap between spatial reasoning and the other evaluated categories for Gemini 2.5 Flash.

The current results provide preliminary evidence that spatial reasoning may become more challenging in scenes containing more objects. However, the limited image sample and uncertainty in pairwise comparisons prevent a conclusive claim.

Further experiments should use more independently generated images per condition, evaluate multiple VLMs, control spatial ambiguity, and report API reliability separately from reasoning accuracy.