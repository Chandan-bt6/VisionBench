# VisionBench — Historical Failure Analysis

## 1. Experiment context

This audit examines the 19 incorrect successful responses from the historical Gemini 2.5 Flash evaluation.

- Historical QA questions: 528
- Successful responses: 507
- Correct responses: 488
- Incorrect successful responses: 19
- API errors: 21
- Historical conditional accuracy: 96.25%
- Affected images: 15
- All 19 incorrect successful responses belong to spatial reasoning.

Accuracy is calculated over successful responses. API errors are excluded from this denominator and reported separately.

## 2. Incorrect responses

| Image ID | Question type | Expected | Predicted |
|---|---|---|---|
| 3003 | Closest pair | B and C | A and C |
| 3004 | Farthest right | C | A |
| 3010 | Farthest left | B | C |
| 5001 | Farthest right | C | E |
| 5001 | Closest pair | A and D | A and E |
| 5005 | Farthest right | E | C |
| 5005 | Closest pair | B and D | A and B |
| 5006 | Farthest left | D | E |
| 5006 | Closest pair | B and E | C and D |
| 5007 | Farthest right | D | A |
| 5008 | Farthest right | E | C |
| 5008 | Closest pair | B and D | A and B |
| 8001 | Farthest right | C | E |
| 8003 | Farthest right | H | C |
| 8003 | Closest pair | G and H | F and G |
| 8004 | Closest pair | F and G | A and D |
| 8005 | Closest pair | B and D | C and F |
| 8006 | Farthest left | G | H |
| 8008 | Farthest right | E | C |
| 8010 | Farthest left | D | F |

Note: The table contains 19 responses across 15 unique images.

## 3. Geometric ambiguity measurements

### Extreme-position questions

The measurement is the horizontal center-coordinate gap between the two most extreme candidate objects.

| Image | Expected | Predicted | Gap (pixels) |
|---|---|---|---:|
| 3004 | C | A | 40.5 |
| 3010 | B | C | 15.5 |
| 5001 | C | E | 12.5 |
| 5005 | E | C | 116.5 |
| 5006 | D | E | 3.0 |
| 5007 | D | A | 8.5 |
| 5008 | E | C | 0.5 |
| 8001 | C | E | 12.5 |
| 8003 | H | C | 5.5 |
| 8006 | G | H | 20.5 |
| 8008 | E | C | 0.5 |
| 8010 | D | F | 37.5 |

### Closest-pair questions

The measurement is the difference between the second-smallest and smallest pairwise center distances.

| Image | Expected pair | Predicted pair | Distance gap (pixels) |
|---|---|---|---:|
| 3003 | B–C | A–C | 46.64 |
| 5001 | A–D | A–E | 5.58 |
| 5005 | B–D | A–B | 65.40 |
| 5006 | B–E | C–D | 11.42 |
| 8003 | G–H | F–G | 9.04 |
| 8004 | F–G | A–D | 1.17 |
| 8005 | B–D | C–F | 22.71 |

## 4. Visual inspection record

Original-resolution images were individually inspected for the following cases.

| Image | Question | Preliminary assessment |
|---|---|---|
| 3003 | Closest pair | Visually distinguishable; incorrect response |
| 5001 | Farthest right | Moderate evidence of error |
| 5001 | Closest pair | Potentially ambiguous |
| 5005 | Farthest right | Visually distinguishable; incorrect response |
| 5006 | Farthest left | Near-tie |
| 5006 | Closest pair | Likely genuine error |
| 5007 | Farthest right | Near-tie |
| 5008 | Farthest right | Highly ambiguous |
| 5008 | Closest pair | Highly ambiguous |
| 8001 | Farthest right | Moderate evidence of error |
| 8003 | Farthest right | Near-tie |
| 8004 | Closest pair | Near-tie |
| 8005 | Closest pair | Strong evidence of error |
| 8006 | Farthest left | Strong evidence of error |
| 8008 | Farthest right | Highly ambiguous |
| 8010 | Farthest left | Strong evidence of error |

The other three images (3004, 3010 and the closest-pair failure in 5005) have not yet received individual original-resolution inspection.

These labels are qualitative manual assessments, not a new scoring system.

## 5. Preliminary observations

1. All 19 incorrect successful responses occurred in spatial reasoning.
2. Errors occurred under all three object-count conditions: 3, 5 and 8 objects.
3. Some incorrect answers involve clearly distinguishable geometric relationships.
4. Other incorrect answers involve very small coordinate differences and should be interpreted cautiously.
5. Object count alone does not explain the observed errors. Accuracy did not decline monotonically as object count increased.

## 6. Limitations

- Multiple questions originate from the same image; question-level observations are not independent.
- Visual inspection is qualitative and may be affected by image scale and display resolution.
- Coordinate gaps do not directly measure perceptual difficulty.
- The ambiguity classifications were made after observing model errors and are therefore post-hoc.
- The historical evaluation used 528 questions. The revised dataset contains 517 questions and must not be mixed with these historical results.
- No revised 517-question evaluation result is established by this audit.
- Only Gemini 2.5 Flash was evaluated in this historical experiment.

## 7. Scoring policy

This audit does not alter the historical evaluation score.

Historical result remains:

- Correct: 488
- Successful responses: 507
- Conditional accuracy: 96.25%
- API errors: 21

Any future ambiguity-filtered analysis must be reported separately, with its filtering criteria and denominator explicitly documented.
