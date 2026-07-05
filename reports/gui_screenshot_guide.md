# GUI Screenshot Guide

**Date:** July 5, 2026
**Scope:** Instructions for capturing publication-ready screenshots of the HCI interface.

## Prerequisites
1. Ensure the `HCI` repository is active.
2. Run the upgraded GUI:
   ```bash
   python src/gui/upgraded_gui.py
   ```

## Demo Mode Usage
To ensure you can capture perfectly stable `IDLE` (OFF) and `ACTIVE` (ON) states for the paper without fighting the random probability generator, I have added a deterministic **Demo Mode**.

### 1. Capturing the IDLE (OFF) State
1. Launch the GUI.
2. Click the **Demo Mode** button until it says `Demo Mode: FORCE OFF`.
3. Click **Start**. 
4. The system will feed deterministic arrays simulating high Alpha/Theta and low Beta/Gamma waves.
5. The bulb will turn OFF, the focus meter will drop to 0%, and the live graph will flatline at 0 probability.
6. Take your screenshot.

### 2. Capturing the ACTIVE (ON) State
1. While the GUI is still running, click the **Demo Mode** button until it says `Demo Mode: FORCE ON`.
2. The system will instantly start feeding deterministic arrays simulating high Beta/Gamma and low Alpha/Theta waves.
3. The bulb will turn ON, the focus meter will max out, and the live graph will flatline at 1.0 probability.
4. Take your screenshot.

### 3. Capturing Normal Simulation
- Click the **Demo Mode** button until it says `Demo Mode: OFF` to return the system to standard pseudo-random simulation sampling.

*Note: The images `bulb_on.png` and `bulb_off.png` must be in the same directory as the script, otherwise fallback coloured squares will be rendered instead.*
