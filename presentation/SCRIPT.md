# Speaker script: CS 577 final talk

**Format:** a 4-minute talk, then 2 minutes of questions. The talk is planned at **3:45**, leaving 15 seconds of slack for handoffs. Press **N** in the deck to see these notes and the timing for each slide.

| # | Slide | Speaker | Starts | Length |
|---|---|---|---|---|
| 1 | Title | Danish | 0:00 | 0:20 |
| 2 | Our setup | Danish | 0:20 | 0:25 |
| 3 | The loss | Muhammad | 0:45 | 0:45 |
| 4 | Equal weights collapse | Omar | 1:30 | 0:45 |
| 5 | No square root, no worse | Omar | 2:15 | 0:30 |
| 6 | Detection mAP | Abdul | 2:45 | 0:35 |
| 7 | The verdict | Abdul | 3:20 | 0:25 |

Talk total: 3:45. Each person speaks for 0:45 to 1:15.

## Handoffs

- **Danish → Muhammad** at the end of slide 2: "Muhammad?"
- **Muhammad → Omar** at the end of slide 3: "Omar tested it."
- **Omar → Abdul** at the end of slide 5: "Abdul?"

## Questions (2:00)

Plan for about 3 questions at roughly 35 seconds each. Abdul is on the verdict slide when questions start, so he routes each question to its owner. The owner presses → to jump to the matching backup slide (B1–B4 come right after the verdict), or types its number in the URL: `#8`–`#11`.

| Likely question | Who answers | Backup slide | Short answer |
|---|---|---|---|
| How does YOLO assign a box to an object? | Danish | B1 (`#8`) | The cell holding the object's centre is responsible; of its 2 boxes, the one with the higher IoU learns the object. |
| Did you verify the gradients numerically? | Muhammad | B2 (`#9`) | Not yet. These are derived by hand; the autograd comparison from our proposal is still to do. |
| Is the comparison fair? Are 3 seeds enough? | Omar | B3 (`#10`) | Only the loss differs, and the code checks this. The collapse happened on 0 of 3 seeds for the paper loss, but we don't trust differences under ~0.03 IoU. |
| Why do so many detections get missed? | Abdul | B4 (`#11`) | They're under-confident, not wrong: 65% are missed at score 0.2, but only 20% at 0.01. Small objects fail under every loss. |
| Why didn't √ help? | Omar | slide 5 (`#5`) | Untested guesses: the sigmoid bounds w and h, Adam rescales updates, and our box sizes span only 10×. |
| Why not VOC? | Danish | none | The CPU budget. The VOC adapter is built and unit-tested but wasn't run on the real data. |

## Rehearsal

- Do one timed run with the notes panel open. If it runs over 4:00, cut slide 5 to one sentence first: "Dropping the square root didn't hurt, so on our task it isn't needed."
- Practise the three handoffs so there's no dead air.

## Slide notes

## 1. Title (Danish, starts 0:00, about 0:20)

Danish: Hi, we're team Pre-formed-A. Our paper is YOLOv1, which predicts every box in a single pass by regression. The paper says its loss only works because of two tricks: the loss weights, and square-root box sizes. We built it and took each trick away.

## 2. Our setup (Danish, starts 0:20, about 0:25)

Danish: YOLO cuts the image into a 7-by-7 grid, and each cell predicts two boxes. We kept it small so it trains on a laptop CPU: synthetic shapes with perfect labels, a four-layer model, and a baseline IoU of about 0.58.

Two differences from the paper matter later: a sigmoid output head and the Adam optimizer. Muhammad?

## 3. The loss (Muhammad, starts 0:45, about 0:45)

Muhammad: This is the paper's loss: five sum-squared terms, with the two tricks circled. Lambda-coord equals 5 boosts the box terms. Lambda-noobj equals 0.5 shrinks the empty-box term, which matters because about 96 of the 98 boxes in an image are empty.

And the size term uses square roots. If you work out the gradient, the same width error pulls about seven times harder on a small box than on a large one. That's the theory. Omar tested it.

## 4. Equal weights collapse (Omar, starts 1:30, about 0:45)

Omar: We trained six loss variants, three seeds each, and the code refuses to run if anything but the loss differs.

First result: set both weights to 1 and training collapses. Mean IoU drops from 0.56 to 0.22. In the first epoch the gradient spikes past 2,700, the confidences get pushed to zero, the sigmoid saturates, and two of three seeds never recover. Neither weight alone does this. It's the ratio that matters, so the paper is right here.

## 5. No square root, no worse (Omar, starts 2:15, about 0:30)

Omar: The second result surprised us: dropping the square root didn't hurt. On small boxes, where it should help, it's a tie. On large boxes, plain width and height is better on every seed, and more stable. So on our task this trick isn't needed. Abdul?

## 6. Detection mAP (Abdul, starts 2:45, about 0:35)

Abdul: I evaluated all 18 models as real detectors. Same story, bigger gaps: mAP 0.38 for the paper loss, 0.01 with equal weights, 0.49 without the square root.

The weak spot for every loss is small objects, less than two grid cells wide. And I retrained all 18 runs on a second machine: every number matched exactly.

## 7. The verdict (Abdul, starts 3:20, about 0:25)

Abdul: So the loss weights are needed, and the square root isn't, at least on our task. The caveats are synthetic data and a small model, so we don't claim this for VOC. Everything is in the repo and reproduces exactly. Thanks. Questions?
