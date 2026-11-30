---
name: YOLO Loss Study
description: A hand-drawn technical zine for a CS 577 talk on whether YOLOv1's loss needs its two tricks.
colors:
  paper: "#fff8e8"
  paper-dot: "#e9dfc6"
  panel-paper: "rgba(255, 252, 243, 0.9)"
  print-white: "#ffffff"
  desk: "#2a261f"
  ink: "#111111"
  ink-soft: "#3b372f"
  ink-faint: "#6b6455"
  rule-dash: "#cbbf9f"
  bar-track: "#e7dcc0"
  highlighter-yellow: "#ffe84d"
  highlighter-pink: "#ff6fae"
  highlighter-teal: "#2dd4bf"
  highlighter-lime: "#c8f05a"
  pink-ink: "#c2185b"
  teal-ink: "#0f766e"
  series-paper: "#257de0"
  series-unit-weights: "#f47230"
  series-direct-wh: "#00b894"
  series-unit-coord: "#f2a600"
  series-unit-noobj: "#ee7fac"
  series-both: "#6a4ce2"
  notes-dark: "#1d1a15"
  notes-cream: "#f4ecd8"
typography:
  display:
    fontFamily: "'Caveat Brush', 'Manrope', sans-serif"
    fontSize: "96px"
    fontWeight: 400
    lineHeight: 0.98
    letterSpacing: "0.01em"
  headline:
    fontFamily: "'Caveat Brush', 'Manrope', sans-serif"
    fontSize: "84px"
    fontWeight: 400
    lineHeight: 0.98
    letterSpacing: "0.01em"
  stat:
    fontFamily: "'Caveat Brush', 'Manrope', sans-serif"
    fontSize: "64px"
    fontWeight: 400
    lineHeight: 1
  title:
    fontFamily: "'Caveat Brush', 'Manrope', sans-serif"
    fontSize: "40px"
    fontWeight: 400
    lineHeight: 1.05
  note:
    fontFamily: "'Caveat Brush', 'Manrope', sans-serif"
    fontSize: "34px"
    fontWeight: 400
    lineHeight: 1.08
  lede:
    fontFamily: "'Manrope', system-ui, sans-serif"
    fontSize: "30px"
    fontWeight: 400
    lineHeight: 1.4
  body:
    fontFamily: "'Manrope', system-ui, sans-serif"
    fontSize: "27px"
    fontWeight: 400
    lineHeight: 1.42
  small:
    fontFamily: "'Manrope', system-ui, sans-serif"
    fontSize: "22px"
    fontWeight: 400
    lineHeight: 1.45
  math:
    fontFamily: "'STIX Two Text', 'Times New Roman', serif"
    fontSize: "38px"
    fontWeight: 400
    lineHeight: 1.75
  mono:
    fontFamily: "'JetBrains Mono', ui-monospace, monospace"
    fontSize: "0.86em"
    fontWeight: 500
    letterSpacing: "-0.01em"
  label:
    fontFamily: "'JetBrains Mono', ui-monospace, monospace"
    fontSize: "24px"
    fontWeight: 700
rounded:
  panel: "14px 10px 16px 9px"
  button: "10px 6px 11px 7px"
  swatch: "5px 3px 6px 3px"
  speaker-swatch: "3px 8px 4px 9px"
  bar: "3px 8px 4px 6px"
  highlighter: "4px 12px 6px 10px / 9px 5px 11px 6px"
  disc: "50%"
spacing:
  page-top: "56px"
  page-x: "72px"
  content-top: "250px"
  panel-gap: "28px"
  panel-gap-wide: "40px"
  panel-pad: "26px 28px"
  foot-bottom: "24px"
  dot-grid: "22px"
components:
  panel:
    backgroundColor: "{colors.panel-paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.panel}"
    padding: "{spacing.panel-pad}"
  panel-number:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
    rounded: "{rounded.disc}"
    size: "46px"
  printout:
    backgroundColor: "{colors.print-white}"
    textColor: "{colors.ink-soft}"
    padding: "14px"
  note:
    textColor: "{colors.ink}"
    typography: "{typography.note}"
  note-pink:
    textColor: "{colors.pink-ink}"
    typography: "{typography.note}"
  note-teal:
    textColor: "{colors.teal-ink}"
    typography: "{typography.note}"
  variant-chip:
    textColor: "{colors.ink}"
    typography: "{typography.label}"
  nav-button:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.button}"
    padding: "8px 14px"
  nav-button-hover:
    backgroundColor: "{colors.highlighter-yellow}"
  speaker-foot:
    textColor: "{colors.ink-soft}"
    height: "46px"
  notes-panel:
    backgroundColor: "{colors.notes-dark}"
    textColor: "{colors.notes-cream}"
    padding: "20px 28px 26px"
---

# Design System: YOLO Loss Study

## Overview

**Creative North Star: "The Napkin Zine"**

The talk is a hand-made technical zine: a friend explains the YOLO loss by sketching it, panel by panel, on warm dot paper. Every page is a fixed 1600 by 900 sheet laid on a dark desk. Ink frames, scribbled underlines, circled terms and doodle arrows carry the structure. Real figures from the study appear as printouts taped onto the page. Four highlighters mark the one line on each page that matters, one highlighter per speaker.

Density is projector density. Type is large (body 27px on a 1600px stage, headlines 84px), and each page holds one claim, its evidence and at most three annotations. Hand-made does not mean loose. Every number sits in tabular figures, variables are set in true math italics, and tensor shapes are in mono. The roughness is in the ink, never in the data.

Motion grammar is drawing. When a page enters, it fades in, its strokes draw on in a staggered order, and its highlighter swipes across the key phrase. Under reduced motion, everything renders already drawn.

**Key Characteristics:**
- Warm dot paper (22px dot grid) on a dark desk, one fixed 16:9 sheet per slide.
- Marker caps for every heading, note and number; Manrope for prose; STIX Two Text for math; JetBrains Mono for tensors and variant names.
- Ink drawn through one shared displacement filter, so every frame, rule and doodle wobbles the same way.
- Four highlighters as fills only, with ink-dark companions for coloured text.
- Data-series colours locked to the matplotlib figures and used for nothing else.
- Irregular corners everywhere, with no uniform radius.

## Colors

A cream-and-ink page lit by four fluorescent highlighters, beside a separate, fixed set of six data-series hues that belong to the figures.

### Primary
- **Marker Yellow** (highlighter-yellow): Danish's highlighter. It also serves as the house default for highlights: tape strips (at 62% alpha, multiplied), text selection, nav-button hover, the shaded responsible cell, and the miss-rate bars.
- **Fluoro Pink** (highlighter-pink): Omar's highlighter, and the swipe on the title's second line.
- **Pool Teal** (highlighter-teal): Muhammad's highlighter, plus the scribble underline on the title page.
- **Lime Pen** (highlighter-lime): Abdul's highlighter. It was added for the fourth speaker because no data series uses this hue.

### Secondary
- **Pink Ink** (pink-ink): highlighter pink darkened to a writing colour (5.5:1 on paper). Used for pink notes, the "not supported" cross, collapse callouts and their arrows.
- **Teal Ink** (teal-ink): teal darkened to a writing colour (5.2:1). Used for teal notes, the "supported" tick, the √ boxes and the focus ring.

### Tertiary (data series, figure-locked)
- **Paper Blue** (series-paper): the paper loss.
- **Ablation Orange** (series-unit-weights): unitWeights.
- **Direct Green** (series-direct-wh): directWh.
- **Coord Amber** (series-unit-coord): unitCoord.
- **Noobj Rose** (series-unit-noobj): unitNoobj.
- **Both Violet** (series-both): unitWeightsDirectWh.

### Neutral
- **Dot Paper** (paper): the page ground, under a dot grid in **Paper Dot** (paper-dot).
- **Panel Paper** (panel-paper): a slightly lighter, 90% opaque sheet inside ink-framed panels.
- **Print White** (print-white): printout stock, the only pure white in the deck.
- **Ink** (ink): headings, frames, doodles, panel number discs, the progress bar fill.
- **Soft Ink** (ink-soft): ledes, captions, small print, footer text.
- **Faint Ink** (ink-faint): the repository URL and other tertiary marginalia (5.5:1).
- **Pencil Dash** (rule-dash): dashed table row rules. **Bar Track** (bar-track): the unfilled progress track.
- **Desk** (desk): the surround outside the stage. **Notes Dark** / **Notes Cream** (notes-dark, notes-cream): the presenter-only notes drawer.

### Named Rules
**The One Pen Per Speaker Rule.** Each speaker owns one highlighter: Danish yellow, Muhammad teal, Omar pink, Abdul lime. Every swipe on a speaker's slide and the swatch in their footer use that pen. The opening and closing headlines are the only exceptions, because they belong to the whole team.

**The Highlighters Never Write Rule.** Highlighter hues are fills, swipes and strokes only. When a note or mark needs a highlighter's colour as text, use its ink companion (pink-ink, teal-ink) instead.

**The Figure Lock Rule.** The six series hues match the matplotlib figures exactly and mean one variant each, wherever they appear: chips, bars, boxes, figure labels. Never use them for decoration or as a speaker's pen. A series swatch always carries a 2px ink border and its mono label, so it is never mistaken for a highlighter of a similar hue.

## Typography

**Display Font:** Caveat Brush (with Manrope, sans-serif)
**Body Font:** Manrope (with system-ui, sans-serif)
**Math Font:** STIX Two Text (with Times New Roman, serif)
**Label/Mono Font:** JetBrains Mono (with ui-monospace, monospace)

**Character:** A brush-marker hand shouts the claim in caps, and a calm geometric sans explains it. Proper math italics and a precise mono keep the science exact inside the sketch.

### Hierarchy
- **Display** (400, 96px, 0.98, uppercase, 0.01em): the title slide headline only, max 1180px wide, balanced wrap.
- **Headline** (400, 84px, 0.98, uppercase): one per slide, under the numbered stop circle, max 1300px wide.
- **Stat** (400, 64px, 1): headline numbers, each with a 22px/600 Manrope caption beneath.
- **Title** (400, 40px, 1.05, uppercase): panel headings. Verdict lines step up to 50px.
- **Note** (400, 34px, 1.08, uppercase): handwritten callouts placed loose on the page, from 23px to 60px, often rotated 1.5 to 4 degrees.
- **Lede** (400, 30px, 1.4, max 60ch, ink-soft): the title slide's subtitle only.
- **Body** (400, 27px, 1.42): prose. Inside panels it is 25px, and bold is 750.
- **Small** (400, 22px, 1.45, ink-soft): caveats and provenance lines.
- **Math** (STIX Two Text, 38px on the loss, 31px in derivations): variables in italic, operators upright.
- **Mono** (500, 0.86em, -0.01em): tensor shapes inline in prose. **Label** (700, 24px): variant chips.

### Named Rules
**The Marker Caps Rule.** Caveat Brush is always uppercase at weight 400. It is used for headings, notes, numbers, table heads, button labels and the speaker's name, and never for a paragraph. Math symbols set inside marker headings drop the caps and switch to STIX italic.

**The Tabular Truth Rule.** Every number that can be compared is set in tabular figures.

## Layout

Each slide is a fixed 1600 by 900 stage, scaled uniformly to fit the window and centred on the desk. There are no breakpoints: the page scales, it does not reflow. Page padding is 56px at the top and 72px at the sides. The stop circle (64px) and the headline sit at top left, and content starts near y = 250px across a 1456px measure. Panels sit in equal or near-equal grid columns with a 28px gap, or 40px for two-up layouts. Figures, notes and doodles are placed absolutely, like collage, with arrows linking each note to its target. The bottom margin is a 46px footer, 24px from the edge: speaker swatch and name, a 220px progress bar, and the "n / 11 · time" count at the right.

## Elevation & Depth

The page is flat paper. Only two things lift. The whole sheet lifts off the desk, and printouts lift off the sheet with a soft, short drop shadow, as if paper was taped onto paper. Panels have no shadow. They are drawn as inked frames.

### Shadow Vocabulary
- **Sheet on desk** (`box-shadow: 0 30px 80px rgba(0,0,0,.35)`): the slide stage only.
- **Taped printout** (`box-shadow: 0 14px 26px -8px rgba(0,0,0,.28), 0 2px 4px rgba(0,0,0,.1)`): figure printouts only.

### Named Rules
**The Paper On Paper Rule.** Depth means one sheet resting on another. Use soft, short, downward shadows, and only on taped printouts.

## Shapes

Nothing is geometric. Corners use four different radii (14px 10px 16px 9px on panels, 10px 6px 11px 7px on buttons), so each box reads as cut by hand. Frames, table header rules and doodles all pass through one shared SVG displacement filter (fractal noise, base frequency 0.035, 2 octaves, seed 7, scale 3.2). Strokes have round caps and joins. Arrowheads are open chevrons that take the stroke colour. Circled terms use a hand-drawn ring with an overshoot past its start. Ticks and crosses are drawn strokes 7px wide. Printouts sit rotated between -1.2 and 1.1 degrees.

**The Rough Ink Rule.** Every ink frame, rule, doodle and mark goes through the shared rough filter. HTML text is never filtered.

**The Draw-On Rule.** Every doodle stroke is a normalised path (pathLength 1, dash 1). When its slide enters, it draws on over 0.9s on the expo-out ease, staggered by a per-stroke delay of about 0.45s to 1.5s. Under reduced motion, strokes render already drawn.

## Components

### Panels
Inked frames that hold one idea each.
- **Corner Style:** irregular (14px 10px 16px 9px).
- **Background:** panel-paper.
- **Border:** a 3px ink frame drawn on a pseudo-layer through the rough filter, so the wobble never touches the text.
- **Internal Padding:** 26px 28px. Headings use Title marker caps.
- **Numbered variant:** a 46px ink disc with the paper-coloured marker numeral, hung across the top-left edge (top -24px, left 22px).

### Taped Printouts (signature)
The study's real figures, shown as paper.
- White stock, 14px padding, the Taped printout shadow, rotated about one degree.
- Two yellow tape strips (120 by 34px, highlighter yellow at 62%, multiply), one over each top corner at -24 and +22 degrees.
- An 18px soft-ink caption that states what the figure shows.

### Highlighter Swipe (signature)
- A two-layer background: the pen colour feathered at both ends, with a faint white sheen at top and bottom. It sits at 74% of the line height, offset to 62%, and its ends are irregularly rounded.
- When the slide enters, it grows from 0 to 100% width over 0.7s after a 0.35s delay, and it clones across line breaks.

### Notes and Marks
- Loose marker-caps callouts in ink, pink-ink or teal-ink, joined to their target by a drawn arrow in the same colour.
- Verdict marks are a 58px drawn tick (teal-ink) or cross (pink-ink), set beside a 40px note.

### Variant Chips
- Mono 700 label beside a 20px swatch in the series hue, with a 2px ink border and irregular corners (5px 3px 6px 3px).
- They are used in tables, stat captions and bar charts, so the colour key never needs a legend.

### Tables
- Marker-caps headers (28px) over a 3px rough ink rule. Rows are separated by 2px dashed pencil rules. Figures are tabular.

### Navigation
- Back, Next and Notes buttons in marker caps (22px), on paper, with a 2px ink border and irregular corners. Hover fills with yellow, press moves 1px down, and disabled drops to 35% opacity. The controls stay hidden until the mouse moves, and keyboard focus reveals them.
- Focus everywhere is a 3px teal-ink outline, offset 3px.
- The notes drawer (press N) slides up from the bottom over 0.35s. It is dark, with a marker-caps yellow heading.

### Stop Number and Speaker Foot
- **Stop number:** a 38px marker numeral inside a hand-drawn ring that draws on.
- **Speaker foot:** a 44 by 20px swatch in the speaker's pen, the name in 28px marker caps, an ink progress bar, and the tabular slide count.

## Do's and Don'ts

### Do:
- **Do** open every slide with the numbered stop circle and one marker-caps headline, with the key phrase in the speaker's highlighter.
- **Do** draw every frame, rule and doodle through the shared rough filter, with round caps, and let it draw on when the slide enters.
- **Do** show real figures as taped printouts, white with two yellow tape strips, rotated about one degree, with a caption.
- **Do** use pink-ink (#c2185b) or teal-ink (#0f766e) when a note needs colour. Otherwise use ink.
- **Do** key every variant by its locked series hue and mono label, wherever it appears.
- **Do** keep corners irregular and take radii from the rounded scale.
- **Do** render everything already drawn and swiped under prefers-reduced-motion.

### Don't:
- **Don't** set text in a raw highlighter hue or a light series hue. The result falls below legible contrast on paper.
- **Don't** give a speaker a series hue as a pen, or use a series hue for anything but its variant.
- **Don't** use uniform border radii or straight, unfiltered ink frames.
- **Don't** put a shadow on panels or use hard offset shadows. Only the sheet and the printouts lift, and softly.
- **Don't** put a kicker or eyebrow label above a headline. The stop number holds that position.
- **Don't** use glyph or emoji icons. Ticks, crosses, arrows and rings are drawn strokes.
- **Don't** set paragraphs in Caveat Brush, or set it in lowercase.
