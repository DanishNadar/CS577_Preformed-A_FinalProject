# Final talk deck

The CS 577 final presentation for team Pre-formed-A. It is a 4-minute talk plus 2 minutes of questions: 7 talk slides planned at 3:45, then 4 backup slides (B1–B4) for questions. All four of us present. The speaker script is in [SCRIPT.md](SCRIPT.md), and the same text is in the deck's notes panel.

## Run it

```bash
cd presentation
python3 -m http.server 8765
# open http://127.0.0.1:8765/index.html in Chrome, then press F for full screen
```

Use a local server rather than opening the file directly, or the fonts and figures may not load. Everything is self-hosted, so the deck works offline.

## Keys

| Key | Action |
|---|---|
| → / Space / Page Down | Next slide |
| ← / Page Up | Previous slide |
| N | Show or hide the speaker notes and timing for the current slide |
| F | Full screen |
| Home / End | First / last slide |

Slides 1–7 are the talk. Slides 8–11 (B1–B4) are backups for questions and are reached with → after the verdict.

A URL like `index.html#9` opens that slide (here, backup B2). Moving the mouse shows Back / Next / Notes buttons in the top-right corner.

## Where the content comes from

Every number on a slide comes from a file in this repository:

| Slides | Source |
|---|---|
| 2, B1 | `README.md` (architecture, baseline results) |
| 3, B2 | `src/losses/yoloLoss.py` (derived by hand) |
| 4–5, B3 | `docs/lossAblations.md`, `docs/lossAblationResults/` and the figures in `docs/figures/lossAblations/` |
| 6–7, B4 | `docs/evaluation.md`, `docs/evaluationResults/` and the figures in `docs/figures/evaluation/` |

`img/` holds copies of those figures. If the results are regenerated, copy the new PNGs over them.

Backup B2's gradients are derived by hand. The numerical check against autograd from the proposal has not been run, and the slide says so. If Muhammad adds that check, replace the footnote on B2 with its numbers.

## Fonts

All are SIL Open Font License, self-hosted in `fonts/`: Caveat Brush (headings), Manrope (body), STIX Two Text (math) and JetBrains Mono (tensor shapes).
