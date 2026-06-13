# FOX2026_Ground_Station

# Ground Control Telemetry Dashboard | Formosan Fox

## The Mission Criticality (Why This Exists)

In aerospace engineering, building a robust flight computer is only half the battle. During a live launch operation, the avionics system generates a massive, continuous stream of raw comma-separated values (CSV) representing quaternions, vector matrices, and filtered kinematics.

This Ground Control Dashboard serves as a vital translation layer, letting humans consume a graphical representation of the high-speed mathematical outputs intuitively. , allowing the launch control team to definitively verify the physical health of the rocket through one glance.

### Key Operational Features:

* **Pre-Flight 3D Verification:** Directly converts the live Madgwick quaternion stream (`qw, qx, qy, qz`) into a real-time, hardware-accelerated 3D OpenGL rendering of the rocket. This provides critical visual confirmation that the mathematical orientation matches the physical vehicle on the launch pad.
* **EKF Trajectory Monitoring:** Utilizes GPU-accelerated rolling plots (`pyqtgraph`) to visualize dynamic acceleration and vertical velocity in real-time. This allows engineers to visually confirm that the Extended Kalman Filter has successfully rejected ground noise before flight.
* **Vehicle Recovery (Live Mapping):** Parses the asynchronous 5Hz GPS data stream and projects the coordinates onto a live, interactive Leaflet web map. This is critical for tracking the airframe's descent and ensuring successful recovery in the field.
* **Automated Flight Archival:** Operates a background threading architecture to seamlessly record all incoming telemetry to persistent CSV files. This ensures no data is dropped during rendering, securing the black-box data required for post-flight analysis and competition scoring.

## Value to the Project

This dashboard transforms the Formosan Fox avionics package from an isolated embedded circuit into a fully operational, testable, and verifiable aerospace system. It ensures mission safety by removing human guesswork from pre-flight checks and guarantees data retention for post-flight engineering reviews.
