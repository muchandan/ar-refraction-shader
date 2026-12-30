import numpy as np

# Camera Hardware Capture Resolution
V4L2_DEVICE = 0
CAM_CAPTURE_W = 1920
CAM_CAPTURE_H = 1080
CAMERA_FX = 900.0
CAMERA_FY = 900.0

# Initial Window Dimensions
INIT_WINDOW_W = 1920
INIT_WINDOW_H = 1080

# Aliases for compatibility
WINDOW_W = INIT_WINDOW_W
WINDOW_H = INIT_WINDOW_H

# Physical Marker & Object Scaling
MARKER_SIZE = 0.07       # 70mm printed marker size (exact metric value for solvePnP)
OBJECT_SCALE = 0.70      # Scale multiplier for the virtual crystal cube
GROUND_QUAD_SCALE = 3.5  # Extent multiplier for ground shadow projection

# Motion Dynamics & Living Cadence
SPIN_SPEED = 0.42          # Base rotational drift speed
BREATH_SPEED = 1.15        # Breathing levitation cadence (rad/s)
HOVER_BASE_Z = 0.02        # 2.0 cm base hovering height
HOVER_BOUNCE_AMP = 0.0085  # 0.85 cm breathing hover amplitude
GYRO_DRIFT_AMP = 0.065     # Subtle gyroscopic tilt amplitude (rad)
TREMOR_AMP = 0.0007        # Micro-tremor amplitude at hover dips (m)
WAKEUP_DURATION = 1.35     # Marker entrance wake-up beat duration (s)
MARKER_LOSS_RESET = 0.50   # Seconds of absence before wake-up resets

# Liquid Core & Optical Parameters
LIQUID_FILL_RATIO = 0.52    # Normalized fill height along cube vertical axis [0..1]
LIQUID_IOR = 1.333          # Refractive index of internal liquid
GLASS_IOR = 1.48            # Refractive index of outer crystal shell
SLOSH_AMP = 0.085           # Bounce-coupled liquid surface tilt amplitude
SLOSH_DAMPING = 0.85        # Damping ratio for secondary slosh harmonic
BEAM_INTENSITY = 0.65       # Internal passing sunlight shaft intensity scale
CORE_GLOW_INTENSITY = 1.15  # Luminous pulsing core intensity
IRIDESCENCE_STRENGTH = 0.42 # Subtle thin-film rim/edge iridescence
CAUSTIC_DISPERSION = 0.0028 # RGB chromatic dispersion offset for ground caustics
CAUSTIC_INTENSITY = 1.35    # Ground caustic brightness multiplier
MOTE_COUNT = 28             # Sparse upward-drifting ambient dust motes

# 3D Directional Sunlight Vector (in Marker Coordinates)
_light = np.array([0.15, -0.22, 0.95], dtype=np.float32)
LIGHT_DIR = _light / np.linalg.norm(_light)

# Precomputed Corner-Tilt Matrix (aligns body-diagonal [-1, -1, -1] with -Z)
TILT_MATRIX = np.array([
    [ 1.0/np.sqrt(2), -1.0/np.sqrt(2),  0.0           ],
    [ 1.0/np.sqrt(6),  1.0/np.sqrt(6), -2.0/np.sqrt(6)],
    [ 1.0/np.sqrt(3),  1.0/np.sqrt(3),  1.0/np.sqrt(3)]
], dtype=np.float32)

CV_TO_GL_4X4 = np.array([
    [ 1,  0,  0,  0],
    [ 0, -1,  0,  0],
    [ 0,  0, -1,  0],
    [ 0,  0,  0,  1]
], dtype=np.float32)
