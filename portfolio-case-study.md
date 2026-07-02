# Autonomous Robotic Systems: Manipulation, Perception, and Navigation

**Portfolio category:** Aerospace robotics, autonomous systems, controls, perception  
**Original context:** AER627 Introduction to Space Robotics, Toronto Metropolitan University  
**Rebuild format:** Simulation-based reconstruction of the original LEGO EV3 projects  
**Tools:** Python, NumPy, Matplotlib, robotics kinematics, occupancy grids, A* search, artificial potential fields

## Overview

This project rebuilds a four-part space robotics course sequence as a coherent autonomous robotics portfolio project. The original work used LEGO Mindstorms EV3 hardware, MATLAB, external camera feedback, and AprilTag markers. Since the physical EV3 kit is no longer available, I reconstructed the engineering workflow through simulation, analysis, and reproducible visualizations. It is presented as a simulation reconstruction of prior EV3 coursework, not as a rerun of the original hardware tests.

The project traces the development of a robotic system from low-level actuation and sensing through manipulation, perception, and mobile robot navigation. The final module integrates the earlier foundations into a vision-guided rover that localizes itself in a mapped workspace, plans a route around obstacles, and tracks the resulting path with differential-drive control.

## Engineering Story

The four modules build on each other:

1. **Actuation and perception foundations** established homing, calibration, actuator error analysis, and AprilTag-style pose uncertainty.
2. **Autonomous sorting** applied sensing and decision logic to classify color-coded objects and route them to bins.
3. **Planar manipulation** used inverse kinematics and interpolated Cartesian trajectories to command a two-link drawing arm.
4. **Vision-guided rover navigation** combined localization, occupancy mapping, path planning, and feedback control.

The result is a compact robotics pipeline: measure the world, estimate robot state, plan motion, command actuators, and evaluate performance.

## Module 1: Actuation and Perception Foundations

The first module models the practical issues that show up before a robot can do useful work: actuator bias, homing repeatability, and camera-based pose uncertainty.

![Actuation and perception foundations](figures/01_actuation_perception_foundations.png)

The rotary actuator model includes a command-dependent bias and random measurement noise. This makes it possible to evaluate whether a calibration curve is needed rather than assuming motor encoder counts directly map to output angle. The homing repeatability plot represents repeated returns to a mechanical limit switch, which is a common way to turn relative encoder measurements into an approximate absolute reference.

The AprilTag uncertainty model captures a key perception tradeoff: as camera distance increases, both translational and rotational pose estimates degrade. This matters in the final rover module because localization noise affects controller stability and obstacle-clearance margin.

## Module 2: Autonomous Sorting Robot

The second module reconstructs the color-coded object sorting project as a decoding and reliability problem.

![Sorting robot decoder](figures/02_sorting_robot_decoder.png)

The simulated labels use three-color patterns that can be read forwards or backwards. This orientation-invariant design reduces sensitivity to how an object enters the scanner. Each code maps to one of four bins, matching the original constraint that multiple object types share a destination.

The decoder is tested under increasing scan noise. Instead of forcing a classification when the scan is ambiguous, the system can reject or retry. This is an important robotics design choice: for many automation tasks, a detected failure is preferable to a confident wrong action.

## Module 3: Planar Drawing Manipulator

The third module models a two-link planar manipulator with a drawing end effector.

![Planar manipulator trajectory](figures/03_planar_manipulator_trajectory.png)

![Manipulator drawing animation](animations/manipulator-drawing.gif)

The arm receives Cartesian line segments, interpolates intermediate points, solves inverse kinematics, and converts the desired drawing path into joint commands. The simulated output includes small backlash, joint noise, and link-flexibility effects so the result is not unrealistically perfect.

This module highlights several useful robotics concepts:

- Reachable workspace and unreachable regions
- Analytical inverse kinematics for a two-link arm
- Cartesian interpolation versus joint-space motion
- Tracking error caused by mechanical nonidealities
- The tradeoff between path resolution, drawing speed, and smoothness

## Module 4: Vision-Guided Rover Navigation

The final module is the flagship portfolio piece. It reconstructs the final project as a simulated mobile robot navigation system.

![Rover navigation planning](figures/04_rover_navigation_planning.png)

![Rover tracking animation](animations/rover-path-tracking.gif)

The simulated rover operates in a 2D occupancy grid with rectangular obstacles. Two planning approaches are compared:

- **Artificial potential fields:** smooth, reactive paths based on attractive goal forces and repulsive obstacle forces.
- **A\* grid search:** discrete shortest-path planning over the occupancy map.

The path-tracking simulation converts planned waypoints into closed-loop differential-drive motion. A heading controller steers the rover toward each waypoint while a speed command moves the robot forward. The resulting trajectory shows how the rover follows the route while respecting obstacle geometry.

## Results Summary

| Module | Test Basis | Result |
| --- | --- | --- |
| Actuator homing repeatability | Simulated 30 homing trials | 1 sigma approximately 0.4 deg |
| Sorting decoder | 160 trials per scan-noise level | 100% correct at 0% scan noise; reject behavior under noise |
| Planar manipulator | 181 interpolated drawing points | Mean tracking error 15.7 mm; max 32.3 mm |
| Rover navigation | 80 x 80 occupancy grid | Final goal error 0.9 grid cells |

## Technical Highlights

- Modeled actuator error, homing variation, and camera-pose uncertainty
- Designed orientation-invariant color labels for robust scan decoding
- Implemented two-link inverse kinematics and Cartesian trajectory generation
- Built occupancy-grid path planning with artificial potential fields and A*
- Simulated differential-drive rover tracking with heading feedback
- Generated reproducible figures and animations for portfolio documentation

## My Contribution

I rebuilt the robotics pipeline in simulation, derived the supporting equations, implemented the kinematics and path-planning models, and generated validation plots and animations for portfolio documentation.

The technical appendix adds the hand-calculation layer behind the page: gear-ratio calculations, camera-pose equations, manipulator kinematics, Jacobians, static loading, differential-drive kinematics, and path-planning equations.

## Aerospace Relevance

The project maps well to aerospace robotics because it touches the same systems-level concerns found in planetary rovers, inspection robots, and autonomous servicing platforms:

- Sensor calibration and uncertainty management
- State estimation from external visual references
- Path planning around known obstacles
- Motion control under actuator and mechanical limitations
- System integration across perception, planning, and control

Although the original class hardware was LEGO-based, the engineering problems are representative of larger robotic systems: the robot still needs to know where it is, understand its environment, choose a safe motion, and execute that motion with imperfect actuators.

## What I Would Improve Next

If I extended this project further, I would add:

- Monte Carlo trials for the rover controller under localization noise
- A dynamic obstacle mode with online replanning
- A pure pursuit or Stanley-style path tracker for smoother rover motion
- A comparison between analytical inverse kinematics and inverse-Jacobian control for the manipulator
- A small web demo where users can move obstacles and regenerate paths interactively

## Repository Notes

The code and generated figures are organized so the project can be dropped into a personal portfolio or GitHub repository. All plots are generated from:

```bash
python3 src/generate_figures.py
python3 src/generate_portfolio_assets.py
```

This makes the portfolio artifact reproducible even without access to the original EV3 hardware.
