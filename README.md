# Autonomous Robotic Systems: Manipulation, Perception, and Navigation

Portfolio-ready simulation reconstruction of four AER627 space robotics projects originally completed with LEGO EV3 hardware.

The original course sequence introduced actuator calibration, AprilTag-based perception, object sorting, manipulator kinematics, and vision-guided mobile robot navigation. This rebuild preserves the engineering story while making the work reproducible without the physical robot kit. It should be presented honestly as a reconstruction, not as a claim that the original hardware experiments were rerun.

## Modules

1. **Actuation and Perception Foundations**
   - Simulated rotary and prismatic actuator calibration
   - Homing repeatability, bias, and noise analysis
   - Camera/AprilTag pose-estimation error model

2. **Autonomous Sorting Robot**
   - Orientation-invariant color-code labels
   - Noisy scan decoding and bin assignment
   - Sorting reliability analysis

3. **Planar Drawing Manipulator**
   - Two-link inverse kinematics
   - Cartesian line interpolation
   - Tracking error and workspace visualization

4. **Vision-Guided Rover Navigation**
   - Differential-drive rover model
   - Occupancy grid, artificial potential field, and A* path comparison
   - Closed-loop waypoint tracking around obstacles

## Contents

- `portfolio-page.html` - standalone portfolio page
- `portfolio-case-study.md` - polished writeup for a portfolio website
- `portfolio-summary.md` - short website/project-card blurb
- `technical-appendix-hand-calculations.tex` - LaTeX hand-calculation appendix
- `data/results-summary.md` - concise results table
- `src/` - reproducible Python simulations
- `figures/` - generated images for the portfolio page
- `animations/` - generated GIF animations

## Repository Structure

```text
autonomous-robotic-systems/
  README.md
  portfolio-page.html
  portfolio-case-study.md
  portfolio-summary.md
  technical-appendix-hand-calculations.tex
  figures/
  animations/
  data/
  src/
```

## Build The Technical Appendix

If LaTeX is installed locally:

```bash
pdflatex technical-appendix-hand-calculations.tex
pdflatex technical-appendix-hand-calculations.tex
```

The second pass resolves the table of contents.

After building, the expected PDF name is:

```text
technical-appendix-hand-calculations.pdf
```

## Rebuild Figures And Portfolio Assets

From this folder:

```bash
python3 src/generate_figures.py
python3 src/generate_portfolio_assets.py
```

The scripts write generated plots into `figures/`, GIFs into `animations/`, and the results table into `data/`.

## My Contribution

For portfolio wording, a concise and honest contribution statement is:

> I rebuilt the robotics pipeline in simulation, derived the supporting equations, implemented the kinematics and path-planning models, and generated validation plots and animations for portfolio documentation.
