import cv2
import numpy as np
import config
from config import CV_TO_GL_4X4, TILT_MATRIX, LIGHT_DIR

def _smoothstep(edge0, edge1, x):
    t = float(np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)

def smooth_rvec(prev_rvec, new_rvec, alpha=0.8):
    """Blends two Rodrigues rotation vectors continuously on SO(3) via SVD projection."""
    r_prev, _ = cv2.Rodrigues(prev_rvec)
    r_new, _ = cv2.Rodrigues(new_rvec)
    r_blend = (1.0 - alpha) * r_prev + alpha * r_new
    u, _, vt = np.linalg.svd(r_blend)
    r_smooth = u @ vt
    if np.linalg.det(r_smooth) < 0.0:
        u[:, -1] *= -1.0
        r_smooth = u @ vt
    rvec_smooth, _ = cv2.Rodrigues(r_smooth)
    return rvec_smooth.astype(np.float32)

def compute_artifact_motion(current_time, wake_elapsed):
    """Computes synchronized breathing levitation, gyroscopic drift, dip micro-tremor, and wake-up beat."""
    wake_t = float(np.clip(wake_elapsed / max(config.WAKEUP_DURATION, 1e-4), 0.0, 1.0))
    wake_ground = 1.0 - (1.0 - wake_t) ** 3
    wake_crystal = _smoothstep(0.10, 0.88, wake_t)
    settle_offset = ((1.0 - wake_t) ** 3) * 0.014
    scale_mult = 0.78 + 0.22 * _smoothstep(0.05, 0.92, wake_t)

    w = config.BREATH_SPEED
    b_raw = (
        np.sin(current_time * w)
        + 0.28 * np.sin(current_time * w * 2.0 - 0.6)
        + 0.10 * np.cos(current_time * w * 3.0)
    )
    breath = float(np.clip(b_raw / 1.25, -1.0, 1.0))
    dip_factor = float(np.clip(0.5 - 0.5 * breath, 0.0, 1.0))

    tremor = (dip_factor ** 3) * config.TREMOR_AMP * np.sin(current_time * 23.0) * np.cos(current_time * 17.0)
    hover_z = float(config.HOVER_BASE_Z + config.HOVER_BOUNCE_AMP * breath + settle_offset + tremor)

    spin_angle = float(current_time * config.SPIN_SPEED + 0.22 * np.sin(current_time * w * 0.7 + 0.4))
    gyro_x = float(
        config.GYRO_DRIFT_AMP * np.sin(current_time * w * 0.85 + 0.3)
        + (dip_factor ** 2) * 0.018 * np.sin(current_time * 19.0)
    )
    gyro_y = float(
        config.GYRO_DRIFT_AMP * 0.85 * np.cos(current_time * w * 0.65 - 0.5)
        + (dip_factor ** 2) * 0.015 * np.cos(current_time * 15.0)
    )

    core_pulse = float(
        np.clip((0.45 + 0.40 * np.sin(current_time * w * 2.0 - 0.4) + 0.35 * dip_factor) * wake_crystal, 0.0, 1.35)
    )

    return {
        "wake_t": wake_t,
        "wake_ground": wake_ground,
        "wake_crystal": wake_crystal,
        "scale_mult": scale_mult,
        "hover_z": hover_z,
        "dip_factor": dip_factor,
        "spin_angle": spin_angle,
        "gyro_xy": (gyro_x, gyro_y),
        "core_pulse": core_pulse,
    }

def get_projection_matrices(fx, fy, cx, cy, w, h, near=0.01, far=100.0):
    proj_raw = np.zeros((4, 4), dtype=np.float32)
    proj_raw[0, 0] = 2.0 * fx / w
    proj_raw[1, 1] = 2.0 * fy / h
    proj_raw[0, 2] = 1.0 - (2.0 * cx / w)
    proj_raw[1, 2] = (2.0 * cy / h) - 1.0
    proj_raw[2, 2] = -(far + near) / (far - near)
    proj_raw[2, 3] = -(2.0 * far * near) / (far - near)
    proj_raw[3, 2] = -1.0
    
    gl_proj = np.ascontiguousarray(proj_raw.T, dtype=np.float32)
    return proj_raw, gl_proj

def compute_letterbox_viewport(win_w, win_h, cam_w, cam_h):
    """Computes a centered viewport preserving the camera aspect ratio."""
    cam_aspect = cam_w / cam_h
    win_aspect = win_w / max(win_h, 1)

    if win_aspect > cam_aspect:
        # Window is wider than camera: Pillarbox (black bars on left/right)
        vp_h = win_h
        vp_w = int(win_h * cam_aspect)
        vp_x = (win_w - vp_w) // 2
        vp_y = 0
    else:
        # Window is taller than camera: Letterbox (black bars on top/bottom)
        vp_w = win_w
        vp_h = int(win_w / cam_aspect)
        vp_x = 0
        vp_y = (win_h - vp_h) // 2

    return vp_x, vp_y, vp_w, vp_h

def compute_modelviews(rvec, tvec, bounce_z, corner_distance, spin_angle, proj_raw, gyro_xy=(0.0, 0.0), scale_mult=1.0):
    c, sn = np.cos(spin_angle), np.sin(spin_angle)
    r_spin = np.array([
        [ c, -sn, 0.0],
        [sn,   c, 0.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float32)

    gx, gy = gyro_xy
    cx_g, sx_g = np.cos(gx), np.sin(gx)
    cy_g, sy_g = np.cos(gy), np.sin(gy)
    r_gyro_x = np.array([
        [1.0,  0.0,   0.0],
        [0.0, cx_g, -sx_g],
        [0.0, sx_g,  cx_g]
    ], dtype=np.float32)
    r_gyro_y = np.array([
        [ cy_g, 0.0, sy_g],
        [  0.0, 1.0,  0.0],
        [-sy_g, 0.0, cy_g]
    ], dtype=np.float32)

    rot_cube_to_marker = r_spin @ r_gyro_y @ r_gyro_x @ TILT_MATRIX
    local_transform = np.eye(4, dtype=np.float32)
    local_transform[:3, :3] = rot_cube_to_marker * float(scale_mult)
    local_transform[2, 3] = bounce_z + corner_distance * float(scale_mult)

    r_mat, _ = cv2.Rodrigues(rvec)
    view_cv = np.eye(4, dtype=np.float32)
    view_cv[:3, :3] = r_mat.astype(np.float32)
    view_cv[:3, 3] = tvec.squeeze().astype(np.float32)

    m_view_ground = CV_TO_GL_4X4 @ view_cv
    m_view_cube   = CV_TO_GL_4X4 @ view_cv @ local_transform

    ground_modelview = np.ascontiguousarray(m_view_ground.T, dtype=np.float32)
    cube_modelview   = np.ascontiguousarray(m_view_cube.T, dtype=np.float32)

    # Local camera position inside cube space
    c_marker = -r_mat.T @ tvec.squeeze()
    c_marker_hom = np.array([c_marker[0], c_marker[1], c_marker[2], 1.0], dtype=np.float32)
    cam_pos_cube = (np.linalg.inv(local_transform) @ c_marker_hom)[:3].astype(np.float32)

    # Coordinate mapping matrices for shaders
    m_marker_to_clip = proj_raw @ m_view_ground
    marker_to_clip_gl = np.ascontiguousarray(m_marker_to_clip.T, dtype=np.float32)
    cube_to_marker_gl = np.ascontiguousarray(local_transform.T, dtype=np.float32)
    cube_rot_gl = np.ascontiguousarray(rot_cube_to_marker.T, dtype=np.float32)

    # Light direction in camera view space for specular glints
    light_cam = r_mat @ LIGHT_DIR
    light_view_dir = (CV_TO_GL_4X4[:3, :3] @ light_cam).astype(np.float32)
    light_view_dir /= np.linalg.norm(light_view_dir)

    # Marker +Z (world-up) and sunlight direction in cube-local space
    up_cube = (rot_cube_to_marker.T @ np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float32)
    up_cube /= np.linalg.norm(up_cube)

    light_dir_cube = (rot_cube_to_marker.T @ LIGHT_DIR).astype(np.float32)
    light_dir_cube /= np.linalg.norm(light_dir_cube)

    return {
        "ground_mv": ground_modelview,
        "cube_mv": cube_modelview,
        "cam_pos_cube": cam_pos_cube,
        "marker_to_clip": marker_to_clip_gl,
        "cube_to_marker": cube_to_marker_gl,
        "cube_rot": cube_rot_gl,
        "light_view_dir": light_view_dir,
        "up_cube": up_cube,
        "light_dir_cube": light_dir_cube,
    }
