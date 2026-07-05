# HCI Timing and Smoothing Analysis

**Date:** July 5, 2026

## Smoothing Implementation
- **Buffer Type:** `collections.deque(maxlen=5)`
- **Tkinter Update Rate:** `100.0` ms (configured via `.after()`)
- **Effective Smoothing Window:** `500.0` ms

## State Transition Rule
The raw probability from the Random Forest model is appended to the deque. The *smoothed probability* is the arithmetic mean of the buffer. The state transitions to ON (Active) if the smoothed probability >= 0.5, else OFF (Inactive).

## Impact
A 500ms effective smoothing window trades immediate raw response for visual stability, preventing the 'Brainwave Bulb' from flickering due to transient physiological noise.