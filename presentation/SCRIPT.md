# Speaker script: CS 577 final talk

Planned length: **9:10**, under the 10-minute limit. Each speaker presents their own part. The same text appears in the deck: press **N** for the notes panel.

| # | Slide | Speaker | Starts | Length |
|---|---|---|---|---|
| 1 | Title | Danish | 0:00 | 0:30 |
| 2 | YOLO in one pass | Danish | 0:30 | 0:50 |
| 3 | Our setup | Danish | 1:20 | 0:50 |
| 4 | The loss | Muhammad | 2:10 | 1:00 |
| 5 | What the gradient sees | Muhammad | 3:10 | 0:50 |
| 6 | Ablation design | Omar | 4:00 | 0:50 |
| 7 | Equal weights collapse | Omar | 4:50 | 1:00 |
| 8 | No square root, no worse | Omar | 5:50 | 0:50 |
| 9 | Detection mAP | Abdul | 6:40 | 0:50 |
| 10 | Where it fails | Abdul | 7:30 | 1:00 |
| 11 | The verdict | Abdul | 8:30 | 0:40 |

Total: 9:10

## Handoffs

- **Danish → Muhammad** at the end of slide 3: "Now Muhammad will walk through the loss."
- **Muhammad → Omar** at the end of slide 5: "Omar will now show what happens when you remove each trick."
- **Omar → Abdul** at the end of slide 8: "Abdul will show what this looks like as an actual detector."

## Likely questions

- **Why not VOC?** The CPU budget. The VOC adapter is implemented and unit-tested, but it hasn't been run on the real data, so we only report synthetic results.
- **Why did the square root not help?** We haven't tested this. The candidates: the sigmoid head bounds w and h to (0, 1), Adam rescales each parameter's update, and our boxes span only 8–80 px. A rerun with the paper's linear head (`model.outputActivation=linear`) would test the first.
- **Are three seeds enough?** For the collapse, yes: 0 of 3 seeds reached the paper loss. For small differences under about 0.03 IoU, no, and we say so.
- **Did you verify the gradients numerically?** Not yet. The derivations are by hand; the autograd comparison from the proposal is still to do.
- **Is it reproducible?** Yes. All 18 runs were retrained on a second machine and matched exactly. Commands are in `docs/lossAblations.md` and `docs/evaluation.md`.

## 1. Title (Danish, 0:00, about 0:30)

Danish: Hi everyone, we're team Pre-formed-A. Our paper is YOLOv1, "You Only Look Once", from CVPR 2016.

YOLO predicts every box in one pass by regression, and the paper says its loss only trains well because of two choices. First, the weights: coordinates count five times, empty cells count half. Second, it regresses the square root of width and height.

Our question is simple: are those tricks actually needed? We built it, then took each one away.

## 2. YOLO in one pass (Danish, 0:30, about 0:50)

Danish: Here's YOLO in one picture. The image is cut into a 7-by-7 grid. The cell that contains an object's centre is responsible for it, like this cell for the circle.

Each cell predicts two boxes, each with x, y, width, height and a confidence, plus three class scores. That gives 13 numbers per cell, so the whole output is a 7 by 7 by 13 tensor.

During training, of the two boxes in a cell, the one that overlaps the object more becomes responsible and learns it. Keep that in mind, because the loss treats responsible and non-responsible boxes very differently.

## 3. Our setup (Danish, 1:20, about 0:50)

Danish: We kept it small so it would train on a laptop CPU. The data is synthetic shapes: circles, squares and triangles, with boxes taken from the exact rendered pixels, so the labels are perfect.

The model is the paper's layout shrunk down: four conv blocks and two fully connected layers, 3.6 million parameters. Trained for 30 epochs, the baseline gets a mean IoU of about 0.58 on the responsible box.

On the right is where we differ from the paper. The big ones are the sigmoid output head and Adam, and they'll matter later. Everything is seeded and covered by 71 tests. Now Muhammad will walk through the loss.

## 4. The loss (Muhammad, 2:10, about 1:00)

Muhammad: This is the paper's loss, equation 3. It's all sum-squared error, in five terms: box centre, box size, confidence for boxes with an object, confidence for boxes without one, and class probabilities.

The two tricks are circled. Lambda-coord equals 5 multiplies the box terms. Lambda-noobj equals 0.5 shrinks the empty-box confidence term. Since about 96 of the 98 predictors in an image are empty, that term would otherwise dominate.

And the size term compares square roots of width and height instead of the raw values. We implemented each term as its own function, so we could test and swap them independently.

## 5. What the gradient sees (Muhammad, 3:10, about 0:50)

Muhammad: Why should these help? Look at the gradients. For the size term with the square root, the gradient for a small error delta is about delta over 2w. It's inversely proportional to the box size. So the same width error pulls seven times harder on a box of width 0.1 than on one of width 0.7. Without the square root, the gradient is 2 delta for every box.

For the empty cells, every non-responsible predictor contributes a gradient of 2 lambda C-hat, pushing its confidence to zero, and there are about 96 of them per image against about 2 responsible ones. Lambda-noobj halves that crowd and lambda-coord boosts the boxes, a ten-to-one ratio.

These derivations are by hand. We haven't yet run the autograd comparison from our proposal. Omar will now show what happens when you remove each trick.

## 6. Ablation design (Omar, 4:00, about 0:50)

Omar: Here's the experiment. The paper loss is the reference. The proposal's two ablations: set both weights to 1, and drop the square root. We added three more to separate the effects: each weight alone, and both ablations together.

Every variant runs on three seeds, 18 runs total. Runs with the same seed share the same data, initialization and shuffle order, and the code refuses to start if anything other than the loss differs.

I also logged the gradients Muhammad just derived. At epoch 1, even with lambda-noobj at 0.5, the empty-cell gradient is almost twice the object one. With lambda 1 it's 2.7 times.

## 7. Equal weights collapse (Omar, 4:50, about 1:00)

Omar: First result: setting both weights to 1 breaks training. Mean IoU drops from 0.56 to 0.22. Two seeds stay stuck near 0.1 for all 30 epochs, and the third only recovers after epoch 11.

The logs show why. In the first epoch, the gradient norm spikes to over 2,700, against about 130 for the paper loss. That pushes every confidence output to zero, the sigmoid saturates, and the gradients vanish, so the model can't climb back out.

Neither weight alone causes it: unitNoobj matches the paper, and unitCoord is only a little worse. What matters is the ratio between the coordinate weight and the no-object weight. So the paper's first claim holds.

## 8. No square root, no worse (Omar, 5:50, about 0:50)

Omar: Second result, which surprised us. Dropping the square root didn't hurt. On small objects, where it's supposed to help, the two are tied. On large objects, regressing w and h directly is better on all three seeds, and it's also much more stable across seeds.

So on our task the square-root trick isn't needed. We have guesses why, and we haven't tested them: our sigmoid head already bounds width and height, Adam rescales updates, and our box sizes only span a factor of ten. So we don't claim this holds on VOC. Abdul will show what this looks like as an actual detector.

## 9. Detection mAP (Abdul, 6:40, about 0:50)

Abdul: I evaluated all 18 final checkpoints as real detectors, with PASCAL-style mAP. The ranking is the same as IoU: equal weights basically detect nothing, with an mAP of 0.01, and dropping the square root is best, at 0.49 against 0.38.

The gap is much bigger in mAP than in IoU, because mAP also depends on the confidence ranking, not just where the box is.

I also retrained all 18 runs from scratch on a different machine. Every number matched Omar's results exactly, so these results are reproducible from the repo.

## 10. Where it fails (Abdul, 7:30, about 1:00)

Abdul: Next I asked where the detectors fail. At the usual 0.2 score threshold, the paper loss misses 65% of objects. But if I lower the threshold to 0.01, only 20% are truly missed. The boxes are there, they're just under-confident. That comes from YOLO's confidence target being the IoU, multiplied by the class probability.

The real weakness is small objects. Anything under 24 pixels is less than two grid cells wide, and every loss fails on it. Even at a 0.01 threshold, 41% get a loose box and 45% are missed. You can see it in the examples: unitWeights finds nothing, directWh finds the big and medium shapes, and nobody finds the small ones. That's the case the square root should have fixed, and it didn't.

## 11. The verdict (Abdul, 8:30, about 0:40)

Abdul: So, the verdict. The loss weights are needed: with equal weights, detection breaks on every seed, and IoU stays collapsed on two of three. What matters is keeping the coordinate weight well above the no-object weight. The square root is not needed on our task: predicting width and height directly was as good or better, even on small objects, which are limited by the grid rather than the loss.

The caveats: this is synthetic data, a small model and three seeds, so we don't claim it carries over to VOC. Everything is in the repo and reproduces exactly. Thanks, we're happy to take questions.
