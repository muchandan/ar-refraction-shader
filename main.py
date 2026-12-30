import argparse
import time
from pathlib import Path
import cv2
import numpy as np
import glfw
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
import platform as sys_platform

import config
import shaders
import geometry
import transforms

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

_ARUCO_DICTS = {
    "6X6_250": cv2.aruco.DICT_6X6_250,
    "4X4_50": cv2.aruco.DICT_4X4_50,
    "5X5_100": cv2.aruco.DICT_5X5_100,
    "APRILTAG_36H11": cv2.aruco.DICT_APRILTAG_36h11,
}

_AUTO_DICT_PRIORITY = ("6X6_250", "4X4_50", "5X5_100", "APRILTAG_36H11")


def _build_detector(dict_key: str):
    """Build an ArUco detector with subpixel corner refinement enabled."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(_ARUCO_DICTS[dict_key])
    aruco_params = cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, "CORNER_REFINE_SUBPIX"):
        aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(aruco_dict, aruco_params)


def _detect_with_dict(gray: np.ndarray, detectors: dict, dict_mode: str, detect_state: dict, allow_scan: bool):
    """Detect ArUco markers using either a fixed dictionary or throttled AUTO scan."""
    active_key = detect_state["active_dict"]
    corners, ids, _ = detectors[active_key].detectMarkers(gray)
    if ids is not None and len(ids) > 0:
        return corners, ids

    if dict_mode == "AUTO" and allow_scan:
        for key, det in detectors.items():
            if key == active_key:
                continue
            c_alt, id_alt, _ = det.detectMarkers(gray)
            if id_alt is not None and len(id_alt) > 0:
                detect_state["active_dict"] = key
                return c_alt, id_alt
    return None, None


def _open_capture(source: str, width: int, height: int):
    """Open an image file, video file, or OS-appropriate camera capture stream."""
    p = Path(source)
    if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read image file: {source}")
        return None, img

    target: int | str = int(source) if source.isdigit() else source
    is_cam = isinstance(target, int) or (isinstance(target, str) and target.startswith("/dev/video"))
    sys_name = sys_platform.system()

    cap = None
    if is_cam:
        if sys_name == "Windows":
            backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)
        elif sys_name == "Darwin":
            backends = (cv2.CAP_AVFOUNDATION, cv2.CAP_ANY)
        else:
            backends = (cv2.CAP_V4L2, cv2.CAP_ANY)
        for be in backends:
            cand = cv2.VideoCapture(target, be)
            if cand.isOpened():
                cap = cand
                break
            cand.release()
    else:
        cand = cv2.VideoCapture(target)
        if cand.isOpened():
            cap = cand

    if cap is None or not cap.isOpened():
        raise RuntimeError(f"Cannot open camera or media source: {source}")

    if is_cam and width > 0 and height > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ret, first = cap.read()
    if not ret or first is None:
        cap.release()
        raise RuntimeError(f"Failed to grab initial frame from: {source}")
    return cap, first


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="AR Volumetric Liquid Crystal Shader over ArUco 6DoF")
    parser.add_argument("--source", default=str(config.V4L2_DEVICE), help="Camera index, /dev/video*, video, or image file")
    parser.add_argument("--dict", default="6X6_250", choices=["AUTO", *list(_ARUCO_DICTS.keys())], help="ArUco dictionary preset (or AUTO)")
    parser.add_argument("--mirror", default="auto", choices=["auto", "on", "off"], help="Horizontal un-mirror mode for mirrored front cameras")
    parser.add_argument("--marker-size", type=float, default=config.MARKER_SIZE, help="Physical marker width in meters")
    parser.add_argument("--hfov", type=float, default=None, help="Optional horizontal FOV in degrees to compute fx/fy")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        cap, first_frame = _open_capture(args.source, config.CAM_CAPTURE_W, config.CAM_CAPTURE_H)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        return 1

    cam_h, cam_w = first_frame.shape[:2]

    if not glfw.init():
        print("[ERROR] Failed to initialize GLFW")
        if cap is not None:
            cap.release()
        return 1

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    if sys_platform.system() == "Darwin":
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)
    glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)

    init_w = min(config.INIT_WINDOW_W, cam_w) if cap is None else config.INIT_WINDOW_W
    init_h = min(config.INIT_WINDOW_H, cam_h) if cap is None else config.INIT_WINDOW_H
    window = glfw.create_window(init_w, init_h, "AR Refraction Shader", None, None)
    if not window:
        glfw.terminate()
        if cap is not None:
            cap.release()
        return 1

    glfw.make_context_current(window)
    glfw.swap_interval(0)

    tracking_state = {}
    mirror_state = {
        "mode": args.mirror,
        "flipped": args.mirror == "on",
        "last_flip_probe": -1.0,
    }

    def _on_key(win, key, _scancode, action, _mods):
        if action != glfw.PRESS:
            return
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q):
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_M:
            mirror_state["flipped"] = not mirror_state["flipped"]
            mirror_state["mode"] = "on" if mirror_state["flipped"] else "off"
            tracking_state.clear()
            print(f"[INFO] Mirror un-flip: {'ON' if mirror_state['flipped'] else 'OFF'}")

    glfw.set_key_callback(window, _on_key)

    # Compile Shaders
    bg_shader = compileProgram(compileShader(shaders.BG_VS, GL_VERTEX_SHADER), 
                               compileShader(shaders.BG_FS, GL_FRAGMENT_SHADER))
    cube_shader = compileProgram(compileShader(shaders.CUBE_VS, GL_VERTEX_SHADER), 
                                 compileShader(shaders.CUBE_FS, GL_FRAGMENT_SHADER))
    shadow_shader = compileProgram(compileShader(shaders.SHADOW_VS, GL_VERTEX_SHADER), 
                                   compileShader(shaders.SHADOW_FS, GL_FRAGMENT_SHADER))
    mote_shader = compileProgram(compileShader(shaders.MOTE_VS, GL_VERTEX_SHADER),
                                 compileShader(shaders.MOTE_FS, GL_FRAGMENT_SHADER))

    shadow_locs = {
        name: glGetUniformLocation(shadow_shader, name)
        for name in (
            "light_dir", "cube_rot", "hover_z", "spin_angle", "s", "scale_mult",
            "quad_fade_radius", "u_time", "caustic_dispersion", "caustic_intensity",
            "wake_ground", "core_pulse", "projection", "modelview",
        )
    }
    cube_locs = {
        name: glGetUniformLocation(cube_shader, name)
        for name in (
            "bg_tex", "cam_pos_cube", "light_view_dir", "cube_to_marker",
            "marker_to_clip", "s", "u_time", "spin_angle", "up_cube",
            "light_dir_cube", "liquid_fill", "liquid_ior", "glass_ior",
            "slosh_amp", "slosh_damping", "beam_intensity",
            "core_pulse", "core_glow_intensity", "iridescence_strength",
            "wake_crystal", "projection", "modelview",
        )
    }
    mote_locs = {
        name: glGetUniformLocation(mote_shader, name)
        for name in (
            "projection", "modelview", "u_time", "s", "hover_z",
            "wake_ground", "core_pulse",
        )
    }

    # Initialize Meshes
    bg_vao = geometry.create_background_quad()
    marker_size = max(0.01, float(args.marker_size))
    ground_extent = marker_size * config.GROUND_QUAD_SCALE
    shadow_vao = geometry.create_ground_quad(ground_extent)
    mote_vao = geometry.create_mote_vao()

    cube_s = float((marker_size * config.OBJECT_SCALE) / 2.0)
    cube_vao, cube_index_count = geometry.create_cube_mesh(cube_s)
    corner_distance = float(cube_s * np.sqrt(3.0))

    # Camera Intrinsic Matrices
    cx, cy = cam_w / 2.0, cam_h / 2.0
    if args.hfov is not None:
        fx = fy = float((0.5 * cam_w) / np.tan(np.radians(args.hfov) * 0.5))
    elif config.CAM_CAPTURE_W > 0 and cam_w != config.CAM_CAPTURE_W:
        scale_f = cam_w / float(config.CAM_CAPTURE_W)
        fx, fy = config.CAMERA_FX * scale_f, config.CAMERA_FY * scale_f
    else:
        fx, fy = config.CAMERA_FX, config.CAMERA_FY

    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    dist = np.zeros(5, dtype=np.float32)
    proj_raw, gl_proj_matrix = transforms.get_projection_matrices(fx, fy, cx, cy, cam_w, cam_h)

    # Physical solvePnP Target
    s_marker = marker_size / 2.0
    obj_points = np.array([
        [-s_marker,  s_marker, 0],
        [ s_marker,  s_marker, 0],
        [ s_marker, -s_marker, 0],
        [-s_marker, -s_marker, 0]
    ], dtype=np.float32)

    # ArUco Detector Setup
    dict_keys = _AUTO_DICT_PRIORITY if args.dict == "AUTO" else (args.dict,)
    detectors = {key: _build_detector(key) for key in dict_keys}
    detect_state = {
        "active_dict": dict_keys[0],
        "last_dict_scan": -1.0,
    }

    # Background Camera Texture
    bg_tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, bg_tex)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, cam_w, cam_h, 0, GL_RGB, GL_UNSIGNED_BYTE, None)

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    print("[INFO] Modular AR Pipeline Running...")
    pending_frame = first_frame

    while not glfw.window_should_close(window):
        if cap is None:
            frame = first_frame
        elif pending_frame is not None:
            frame = pending_frame
            pending_frame = None
        else:
            ret, frame = cap.read()
            if not ret or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue

        # 1. Detect Markers from Camera Frame (auto un-mirroring if driver flipped stream)
        now_mono = time.perf_counter()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        allow_dict_scan = (now_mono - detect_state["last_dict_scan"]) >= 0.15

        primary_gray = cv2.flip(gray, 1) if mirror_state["flipped"] else gray
        corners, ids = _detect_with_dict(primary_gray, detectors, args.dict, detect_state, allow_dict_scan)

        if (ids is None or len(ids) == 0) and mirror_state["mode"] == "auto":
            if (now_mono - mirror_state["last_flip_probe"]) >= 0.15:
                mirror_state["last_flip_probe"] = now_mono
                alt_gray = gray if mirror_state["flipped"] else cv2.flip(gray, 1)
                c_alt, id_alt = _detect_with_dict(alt_gray, detectors, args.dict, detect_state, allow_dict_scan)
                if id_alt is not None and len(id_alt) > 0:
                    mirror_state["flipped"] = not mirror_state["flipped"]
                    tracking_state.clear()
                    corners, ids = c_alt, id_alt
                    print(f"[INFO] Auto un-mirror {'ENABLED' if mirror_state['flipped'] else 'DISABLED'}")

        if allow_dict_scan and args.dict == "AUTO":
            detect_state["last_dict_scan"] = now_mono

        if mirror_state["flipped"]:
            frame = cv2.flip(frame, 1)

        # 2. Compute Viewport to Preserve Camera Aspect Ratio in any window size
        win_w, win_h = glfw.get_framebuffer_size(window)
        vp_x, vp_y, vp_w, vp_h = transforms.compute_letterbox_viewport(win_w, win_h, cam_w, cam_h)

        # Clear entire window to black letterbox
        glViewport(0, 0, win_w, win_h)
        glClearColor(0.04, 0.04, 0.05, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        # Restrict rendering to the aspect-locked viewport
        glViewport(vp_x, vp_y, vp_w, vp_h)

        # Upload Camera Feed
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        glBindTexture(GL_TEXTURE_2D, bg_tex)
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, cam_w, cam_h, GL_RGB, GL_UNSIGNED_BYTE, frame_rgb)

        # 3. Background Video Pass
        glDisable(GL_DEPTH_TEST)
        glUseProgram(bg_shader)
        glBindVertexArray(bg_vao)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)
        glEnable(GL_DEPTH_TEST)

        # 4. AR Rendering Pass
        if ids is not None and len(ids) > 0:
            current_time = glfw.get_time()
            flat_ids = ids.flatten()

            for i, raw_id in enumerate(flat_ids):
                marker_id = int(raw_id)
                marker_corners = corners[i].reshape(-1, 2)

                succ, rvec, tvec = cv2.solvePnP(obj_points, marker_corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if succ:
                    # Exponential Smoothing & Wake-Up State Tracking
                    prev = tracking_state.get(marker_id)
                    if prev is None or (current_time - prev["last_seen"]) > config.MARKER_LOSS_RESET:
                        tracking_state[marker_id] = {
                            "rvec": rvec,
                            "tvec": tvec,
                            "first_seen": current_time,
                            "last_seen": current_time,
                        }
                    else:
                        rvec = transforms.smooth_rvec(prev["rvec"], rvec, alpha=0.8)
                        tvec = prev["tvec"] * 0.2 + tvec * 0.8
                        prev["rvec"] = rvec
                        prev["tvec"] = tvec
                        prev["last_seen"] = current_time

                    state = tracking_state[marker_id]
                    motion = transforms.compute_artifact_motion(current_time, current_time - state["first_seen"])

                    m = transforms.compute_modelviews(
                        rvec, tvec, motion["hover_z"], corner_distance,
                        motion["spin_angle"], proj_raw,
                        gyro_xy=motion["gyro_xy"], scale_mult=motion["scale_mult"],
                    )

                    # Render Physical Asymmetrical Per-Face Caustics & Ground Ripples
                    glDepthMask(GL_FALSE)
                    glUseProgram(shadow_shader)
                    glUniform3fv(shadow_locs["light_dir"], 1, config.LIGHT_DIR)
                    glUniformMatrix3fv(shadow_locs["cube_rot"], 1, GL_FALSE, m["cube_rot"])
                    glUniform1f(shadow_locs["hover_z"], motion["hover_z"])
                    glUniform1f(shadow_locs["spin_angle"], motion["spin_angle"])
                    glUniform1f(shadow_locs["s"], cube_s)
                    glUniform1f(shadow_locs["scale_mult"], motion["scale_mult"])
                    glUniform1f(shadow_locs["quad_fade_radius"], ground_extent)
                    glUniform1f(shadow_locs["u_time"], float(current_time))
                    glUniform1f(shadow_locs["caustic_dispersion"], config.CAUSTIC_DISPERSION)
                    glUniform1f(shadow_locs["caustic_intensity"], config.CAUSTIC_INTENSITY)
                    glUniform1f(shadow_locs["wake_ground"], motion["wake_ground"])
                    glUniform1f(shadow_locs["core_pulse"], motion["core_pulse"])
                    glUniformMatrix4fv(shadow_locs["projection"], 1, GL_FALSE, gl_proj_matrix)
                    glUniformMatrix4fv(shadow_locs["modelview"], 1, GL_FALSE, m["ground_mv"])

                    glBindVertexArray(shadow_vao)
                    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)

                    # Render Sparse Upward-Drifting Ambient Dust Motes
                    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
                    glUseProgram(mote_shader)
                    glUniformMatrix4fv(mote_locs["projection"], 1, GL_FALSE, gl_proj_matrix)
                    glUniformMatrix4fv(mote_locs["modelview"], 1, GL_FALSE, m["ground_mv"])
                    glUniform1f(mote_locs["u_time"], float(current_time))
                    glUniform1f(mote_locs["s"], cube_s)
                    glUniform1f(mote_locs["hover_z"], motion["hover_z"])
                    glUniform1f(mote_locs["wake_ground"], motion["wake_ground"])
                    glUniform1f(mote_locs["core_pulse"], motion["core_pulse"])
                    glBindVertexArray(mote_vao)
                    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, config.MOTE_COUNT)
                    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                    glDepthMask(GL_TRUE)

                    # Render 3D Volumetric Crystal Cube
                    glEnable(GL_CULL_FACE)
                    glCullFace(GL_BACK)
                    glUseProgram(cube_shader)
                    glActiveTexture(GL_TEXTURE0)
                    glBindTexture(GL_TEXTURE_2D, bg_tex)
                    glUniform1i(cube_locs["bg_tex"], 0)
                    glUniform3fv(cube_locs["cam_pos_cube"], 1, m["cam_pos_cube"])
                    glUniform3fv(cube_locs["light_view_dir"], 1, m["light_view_dir"])
                    glUniformMatrix4fv(cube_locs["cube_to_marker"], 1, GL_FALSE, m["cube_to_marker"])
                    glUniformMatrix4fv(cube_locs["marker_to_clip"], 1, GL_FALSE, m["marker_to_clip"])
                    glUniform1f(cube_locs["s"], cube_s)
                    glUniform1f(cube_locs["u_time"], float(current_time))
                    glUniform1f(cube_locs["spin_angle"], motion["spin_angle"])
                    glUniform3fv(cube_locs["up_cube"], 1, m["up_cube"])
                    glUniform3fv(cube_locs["light_dir_cube"], 1, m["light_dir_cube"])
                    glUniform1f(cube_locs["liquid_fill"], config.LIQUID_FILL_RATIO)
                    glUniform1f(cube_locs["liquid_ior"], config.LIQUID_IOR)
                    glUniform1f(cube_locs["glass_ior"], config.GLASS_IOR)
                    glUniform1f(cube_locs["slosh_amp"], config.SLOSH_AMP)
                    glUniform1f(cube_locs["slosh_damping"], config.SLOSH_DAMPING)
                    glUniform1f(cube_locs["beam_intensity"], config.BEAM_INTENSITY)
                    glUniform1f(cube_locs["core_pulse"], motion["core_pulse"])
                    glUniform1f(cube_locs["core_glow_intensity"], config.CORE_GLOW_INTENSITY)
                    glUniform1f(cube_locs["iridescence_strength"], config.IRIDESCENCE_STRENGTH)
                    glUniform1f(cube_locs["wake_crystal"], motion["wake_crystal"])
                    glUniformMatrix4fv(cube_locs["projection"], 1, GL_FALSE, gl_proj_matrix)
                    glUniformMatrix4fv(cube_locs["modelview"], 1, GL_FALSE, m["cube_mv"])

                    glBindVertexArray(cube_vao)
                    glDrawElements(GL_TRIANGLES, cube_index_count, GL_UNSIGNED_INT, None)
                    glDisable(GL_CULL_FACE)

        glfw.swap_buffers(window)
        glfw.poll_events()

    if cap is not None:
        cap.release()
    glfw.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

