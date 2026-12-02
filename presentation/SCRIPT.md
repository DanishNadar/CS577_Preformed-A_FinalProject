# CS 577 final talk: read-aloud script

**Team Pre-formed-A · YOLOv1 loss study**

4-minute talk (planned at 3:45), then 2 minutes of questions. Read the lines in quotes word for word. Lines in **[brackets]** are what's on screen and when to press **→**.

**Before you start:** open the deck with `presentation/index.html` on slide 1 and press **F** for full screen. Whoever is speaking either holds the clicker or says "next slide" to the person at the laptop.

| Time | Slide on screen | Speaker |
|---|---|---|
| 0:00 | 1 · Title | Danish |
| 0:20 | 2 · Our setup | Danish |
| 0:45 | 3 · The loss | Muhammad |
| 1:30 | 4 · Equal weights collapse | Omar |
| 2:15 | 5 · No square root, no worse | Omar |
| 2:45 | 6 · Detection mAP | Abdul |
| 3:20 | 7 · The verdict | Abdul |
| 3:45 | 7 stays up for questions | Abdul routes them |

---

## DANISH (0:00 – 0:45)

**[SLIDE 1 · Title. On screen when you start.]**

> Hi everyone, we're team Pre-formed-A. For our project, we looked at YOLOv1, an object detection model that predicts bounding boxes in a single pass.
> 
> We wanted to understand how important two of its loss function design choices actually are: loss weighting and square-root box dimensions. So, we recreated the loss and tested what happens when we remove each one.

**[Press → to SLIDE 2 · Our setup]**

> "YOLO divides an image into a 7-by-7 grid, with each cell predicting two bounding boxes.
>
> To keep training manageable on a laptop CPU, we used synthetic shapes and a simple four-layer model, achieving a baseline IoU of about 0.58.
>
> We also used a sigmoid output layer and the Adam optimizer, which become important when interpreting our results.
>
> I'll hand it over to Muhammad to explain the loss function."

---

## MUHAMMAD (0:45 – 1:30)

**[Press → to SLIDE 3 · The loss]**

> "This is the paper's loss: five sum-squared terms, with the two tricks circled.
>
> Lambda-coord equals 5 boosts the box terms. Lambda-noobj equals 0.5 shrinks the empty-box term. That matters because about 96 of the 98 boxes in an image are empty.
>
> And the size term uses square roots. If you work out the gradient, the same width error pulls about seven times harder on a small box than on a large one.
>
> That's the theory. Omar tested it."

---

## OMAR (1:30 – 2:45)

**[Press → to SLIDE 4 · Equal weights collapse]**

> "We trained six loss variants, three seeds each, and the code refuses to run if anything but the loss differs.
>
> First result: set both weights to 1 and training collapses. Mean IoU drops from 0.56 to 0.22.
>
> In the first epoch the gradient spikes past 2,700, the confidences get pushed to zero, the sigmoid saturates, and two of three seeds never recover.
>
> Neither weight alone does this. It's the ratio that matters, so the paper is right here."

**[Press → to SLIDE 5 · No square root, no worse]**

> "The second result surprised us: dropping the square root didn't hurt.
>
> On small boxes, where it should help, it's a tie. On large boxes, plain width and height is better on every seed, and more stable.
>
> So on our task this trick isn't needed.
>
> Abdul?"

---

## ABDUL (2:45 – 3:45)

**[Press → to SLIDE 6 · Detection mAP]**

> "I evaluated all 18 models as real detectors. Same story, bigger gaps: mAP 0.38 for the paper loss, 0.01 with equal weights, and 0.49 without the square root.
>
> The weak spot for every loss is small objects, less than two grid cells wide.
>
> And I retrained all 18 runs on a second machine: every number matched exactly."

**[Press → to SLIDE 7 · The verdict]**

> "So the loss weights are needed, and the square root isn't, at least on our task.
>
> The caveats are synthetic data and a small model, so we don't claim this for VOC.
>
> Everything is in the repo and reproduces exactly. Thanks. Questions?"

**[Leave SLIDE 7 up. Do not press → until a question needs a backup slide.]**

---

## QUESTIONS (2:00)

Abdul listens to each question and hands it to the owner: "Omar, do you want that one?" The owner jumps to the backup slide by typing its number at the end of the URL (for example `#10`) or pressing → from the verdict. Plan for about 3 questions at about 35 seconds each.

**"How does YOLO decide which box predicts an object?"** · Danish · **[SLIDE B1 · `#8`]**

> "The grid cell that holds the object's centre is responsible for it. That cell has two boxes, and whichever one already overlaps the object more, the one with the higher IoU, is the one trained on it."

**"Did you check the gradients numerically?"** · Muhammad · **[SLIDE B2 · `#9`]**

> "Not yet. The gradients on this slide are derived by hand. The comparison against autograd from our proposal is still to do, so we present this as a derivation, not a verified number."

**"Is the comparison fair? Are three seeds enough?"** · Omar · **[SLIDE B3 · `#10`]**

> "Only the loss changes between runs: same data, seeds and optimizer, and the code checks that before training. The collapse is big: two of three seeds with equal weights, none with the paper loss. But with three seeds we don't trust differences smaller than about 0.03 IoU."

**"Why do so many detections get missed?"** · Abdul · **[SLIDE B4 · `#11`]**

> "Mostly they're under-confident, not wrong. At a score threshold of 0.2 we miss 65 percent of objects, but at 0.01 only 20 percent. Small objects fail under every loss."

**"Why didn't the square root help?"** · Omar · **[SLIDE 5 · `#5`]**

> "We haven't tested why, but we have three guesses. The sigmoid already bounds width and height. Adam rescales the updates, so gradient size matters less. And our box sizes only span about ten times, much less than in real photos."

**"Why not run it on VOC?"** · Danish · **[no slide; stay where you are]**

> "Compute. We trained on a CPU. The VOC data adapter is built and unit-tested, but we didn't run it on the real dataset, so we don't claim anything for VOC."

**When time is called** · Abdul:

> "Thanks, everyone."

---

## Rehearsal

- Do one timed run. If it runs over 4:00, cut slide 5 down to one sentence: "Dropping the square root didn't hurt, so on our task it isn't needed. Abdul?"
- Practise the three handoffs ("Muhammad?", "Omar tested it.", "Abdul?") so there's no dead air.
- Press **N** in the deck to see the same lines on screen beside each slide.
