# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Static HTML/CSS/JS, no build step, inferred: the repository is a Python/PyTorch project with no web stack. The presentation lives in `presentation/` and opens from a local static server.

## Users

The CS 577 Deep Learning instructor and classmates at Illinois Tech (Fall 2026), watching a final-project talk of under 10 minutes on a projector. The four team members (Danish Nadar, Omar Ashurbayov, Abdul Mueed Mohammed, Muhammad Ahmad Hasan) present it, each covering their own part.

## Product Purpose

An "annotated and executable model" study of YOLOv1 (Redmon et al., CVPR 2016). It tests the paper's claim that its loss trains stably and localizes well because of two design choices: the weights λcoord = 5 and λnoobj = 0.5, and regressing √w, √h. The test uses a small tested PyTorch implementation and controlled ablations. Success is a clear, honest answer to whether each choice matters, backed by reproducible evidence.

## Positioning

The team re-implemented the paper's loss term by term, then removed each design choice one at a time under identical data, seeds and optimizer settings. Six loss variants were trained, each on three seeds. The weights turned out to matter: setting both to 1 collapses training. The square root did not: removing it was as good or better on this task. Every number was reproduced exactly on a second machine.

## Operating Context

The talk is given live from a laptop to a projector, with each member speaking to their own section. The deck has to read from the back of a classroom and fit under 10 minutes.

## Capabilities and Constraints

- Model: 112×112 input, 4 conv blocks + 2 FC layers, 7×7 grid, B = 2, C = 3, output (N, 7, 7, 13), 3.64M parameters, sigmoid head.
- Data: synthetic shapes (circle, square, triangle), 2,000 train / 500 val images, 1-3 objects of 8-80 px. The VOC 2007 adapter exists but was not used for the reported results.
- Training: Adam with lr 1e-3, batch 32, 30 epochs, CPU.
- Ablations: paper, unitWeights, directWh, unitCoord, unitNoobj and unitWeightsDirectWh; seeds 577, 1 and 2.
- The gradient-vs-autograd numerical check from the proposal has not been run. Gradients may be presented as derivations only, never as verified numbers.

## Evidence on Hand

- `docs/lossAblations.md`, `docs/lossAblationResults/`: Omar's ablation tables and figures (`docs/figures/lossAblations/`).
- `docs/evaluation.md`, `docs/evaluationResults/`: Abdul's mAP and error-analysis tables and figures (`docs/figures/evaluation/`).
- `README.md`: Danish's baseline, its architecture and the baseline training curve table.
- `Pre-formed-A_CS577___Project_Proposal.pdf`: the proposal.
- None of these exist: VOC results, a numerical gradient check, a comparison against the full-size YOLO. They must not be implied.

## Product Principles

- Report what was measured, including the result that contradicts the paper.
- Every number on screen traces back to a file in `docs/`.
- Say where the setting differs from the paper (small model, synthetic data, sigmoid head, Adam).
- Credit each member's part explicitly.
