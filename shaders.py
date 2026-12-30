# --- Background Video Shaders ---
BG_VS = """#version 330
layout(location=0) in vec2 pos; 
layout(location=1) in vec2 uv;
out vec2 v_uv; 

void main() { 
    gl_Position = vec4(pos, 0.0, 1.0); 
    v_uv = uv; 
}"""

BG_FS = """#version 330
in vec2 v_uv; 
out vec4 color; 
uniform sampler2D tex;

void main() { 
    color = texture(tex, v_uv); 
}"""

# --- 3D Crystal Cube Shaders ---
CUBE_VS = """#version 330
layout(location=0) in vec3 pos;
out vec3 v_pos;
out vec3 v_view_pos;
out vec4 v_clip_pos;

uniform mat4 projection; 
uniform mat4 modelview;

void main() { 
    v_pos = pos;
    vec4 view_p = modelview * vec4(pos, 1.0);
    v_view_pos = view_p.xyz;
    v_clip_pos = projection * view_p;
    gl_Position = v_clip_pos; 
}"""

CUBE_FS = """#version 330
in vec3 v_pos;
in vec3 v_view_pos;
in vec4 v_clip_pos;
out vec4 color;

uniform sampler2D bg_tex;
uniform mat4 cube_to_marker;
uniform mat4 marker_to_clip;
uniform mat4 modelview;
uniform vec3 cam_pos_cube;
uniform vec3 light_view_dir;
uniform float s;

uniform float u_time;
uniform float spin_angle;
uniform vec3 up_cube;
uniform vec3 light_dir_cube;
uniform float liquid_fill;
uniform float liquid_ior;
uniform float glass_ior;
uniform float slosh_amp;
uniform float slosh_damping;
uniform float beam_intensity;
uniform float core_pulse;
uniform float core_glow_intensity;
uniform float iridescence_strength;
uniform float wake_crystal;

float rayBoxExit(vec3 orig, vec3 dir, float half_s) {
    vec3 invR = 1.0 / (abs(dir) + vec3(1e-5)) * sign(dir);
    vec3 t_plus  = ( vec3(half_s) - orig) * invR;
    vec3 t_minus = (-vec3(half_s) - orig) * invR;
    vec3 t_far   = max(t_plus, t_minus);
    return max(0.001, min(min(t_far.x, t_far.y), t_far.z));
}

vec3 boxFaceNormal(vec3 p, float half_s) {
    vec3 a = abs(p / half_s);
    float max_a = max(max(a.x, a.y), a.z);
    return normalize(step(vec3(max_a - 0.001), a) * sign(p));
}

float evalMeniscus(vec3 p, float half_s) {
    vec3 a = abs(p / half_s);
    float wall_prox = max(max(a.x, a.y), a.z);
    float edge = smoothstep(0.60, 1.0, wall_prox);
    return edge * edge * (0.065 * half_s);
}

vec3 evalMeniscusTilt(vec3 p, vec3 t1, vec3 t2, float half_s) {
    vec3 a = abs(p / half_s);
    float wall_prox = max(max(a.x, a.y), a.z);
    vec3 wall_out = step(vec3(wall_prox - 0.02), a) * sign(p);
    vec2 out_2d = vec2(dot(wall_out, t1), dot(wall_out, t2));
    float slope = smoothstep(0.60, 1.0, wall_prox) * 0.34;
    return (t1 * out_2d.x + t2 * out_2d.y) * slope;
}

void evalLiquidRipples(vec2 q, float time, out float h_off, out vec2 grad_q) {
    float p1 = dot(q, vec2(4.2, 2.8)) - time * 3.2;
    float p2 = dot(q, vec2(-3.1, 4.7)) + time * 2.5;
    float qr_raw = length(q);
    float qr = max(qr_raw, 1e-4);
    float qa = (qr_raw > 1e-4) ? atan(q.y, q.x) : 0.0;
    float p3 = qr * 6.5 - time * 3.8 + 2.0 * cos(qa * 3.0 + time * 1.4);

    float w1 = sin(p1);
    float w2 = sin(p2);
    float w3 = sin(p3);
    h_off = w1 * 0.45 + w2 * 0.35 + w3 * 0.30;

    vec2 rq = q / qr;
    vec2 aq = vec2(-q.y, q.x) / (qr * qr);
    vec2 dp3 = rq * 6.5 - aq * (6.0 * sin(qa * 3.0 + time * 1.4));
    grad_q = cos(p1) * vec2(4.2, 2.8) * 0.45
           + cos(p2) * vec2(-3.1, 4.7) * 0.35
           + cos(p3) * dp3 * 0.30;
}

float evalBeamCorridor(
    vec3 seg_ro, vec3 seg_rd, float seg_len,
    vec3 b0, vec3 b_dir, float half_s,
    vec3 up, float h0, vec3 n_liq_base, vec3 t1, vec3 t2, float time
) {
    if (seg_len <= 1e-5) return 0.0;
    vec3 w0 = seg_ro - b0;
    float b = dot(seg_rd, b_dir);
    float d_dot = dot(seg_rd, w0);
    float e_dot = dot(b_dir, w0);
    float denom = max(1.0 - b * b, 1e-4);
    float u_c = clamp((e_dot - b * d_dot) / denom, -0.35 * half_s, 2.4 * half_s);

    vec3 q_pt = b0 + b_dir * u_c;
    float t_best = clamp(dot(q_pt - seg_ro, seg_rd), 0.0, seg_len);
    vec3 p_pt = seg_ro + seg_rd * t_best;

    float dist_beam = length(p_pt - q_pt);
    float db = dist_beam / (0.28 * half_s);
    float radial = exp(-(db * db));
    float atten = exp(-max(u_c, 0.0) / (2.2 * half_s));

    float plane_h = dot(p_pt - up * h0, n_liq_base);
    float submerge = mix(0.22, 1.0, smoothstep(0.14 * half_s, -0.08 * half_s, plane_h));

    vec2 q_pt2d = vec2(dot(p_pt, t1), dot(p_pt, t2)) / half_s;
    float r_h;
    vec2 r_grad;
    evalLiquidRipples(q_pt2d, time, r_h, r_grad);
    float caustic_focus = 0.72 + 0.42 * pow(clamp(0.5 + 0.5 * r_h, 1e-4, 1.0), 1.5);
    float pd = max(dot(seg_rd, b_dir), 0.0);
    float phase = 0.65 + 0.35 * (pd * pd);

    return radial * atten * submerge * caustic_focus * phase;
}

void main() {
    // 1. Ray through local cube space [-s, s]^3
    vec3 ro = v_pos;
    vec3 rd = normalize(v_pos - cam_pos_cube);

    vec3 N_local = boxFaceNormal(v_pos, s);
    vec2 f_uv = (abs(N_local.x) > 0.5) ? v_pos.yz : ((abs(N_local.y) > 0.5) ? v_pos.xz : v_pos.xy);
    f_uv /= s;

    // Convex facet crowning
    float r2 = dot(f_uv, f_uv);
    vec2 crown_tilt = f_uv * (0.5 + r2 * 0.5) * 0.12;
    vec3 N_crowned = N_local;
    if (abs(N_local.x) > 0.5)      N_crowned.yz += crown_tilt;
    else if (abs(N_local.y) > 0.5) N_crowned.xz += crown_tilt;
    else                           N_crowned.xy += crown_tilt;
    N_crowned = normalize(N_crowned);

    // 2. Gravity-level orthonormal liquid frame in cube space
    vec3 up = normalize(up_cube);
    vec3 ref_axis = (abs(up.z) < 0.9) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 u_axis = normalize(cross(ref_axis, up));
    vec3 v_axis = normalize(cross(up, u_axis));

    float cs = cos(-spin_angle);
    float sn = sin(-spin_angle);
    vec3 t1 = u_axis * cs + v_axis * sn;
    vec3 t2 = -u_axis * sn + v_axis * cs;

    float slosh1 = cos(spin_angle * 3.0) * slosh_amp;
    float slosh2 = sin(spin_angle * 1.5 + u_time * 1.1) * slosh_amp * slosh_damping;
    vec3 N_liq_base = normalize(up + t1 * slosh1 + t2 * slosh2);
    float h0 = (2.0 * liquid_fill - 1.0) * (s * 1.7320508);

    // Entry height relative to liquid plane + meniscus + ripples
    vec2 q_ro = vec2(dot(ro, t1), dot(ro, t2)) / s;
    float r_h_ro;
    vec2 r_grad_ro;
    evalLiquidRipples(q_ro, u_time, r_h_ro, r_grad_ro);
    float h_ro = dot(ro - up * h0, N_liq_base) - evalMeniscus(ro, s) - r_h_ro * (0.022 * s);

    // 3. Snell's Law entry refraction (submerged liquid vs upper air/glass)
    float entry_ior = (h_ro < 0.0) ? liquid_ior : glass_ior;
    vec3 refr_in = refract(rd, N_crowned, 1.0 / entry_ior);
    if (length(refr_in) < 0.1) refr_in = rd;

    float t_exit = rayBoxExit(ro, refr_in, s);
    vec3 exit_pos = ro + refr_in * t_exit;

    vec2 q_ex = vec2(dot(exit_pos, t1), dot(exit_pos, t2)) / s;
    float r_h_ex;
    vec2 r_grad_ex;
    evalLiquidRipples(q_ex, u_time, r_h_ex, r_grad_ex);
    float h_ex = dot(exit_pos - up * h0, N_liq_base) - evalMeniscus(exit_pos, s) - r_h_ex * (0.022 * s);

    // 4. Dual-medium analytic liquid surface split
    float air_len = 0.0;
    float liquid_len = 0.0;
    vec3 liq_ro = ro;
    vec3 liq_rd = refr_in;
    float liq_t_max = 0.0;
    vec3 out_dir = refr_in;
    vec3 surf_sheen = vec3(0.0);

    vec3 L_cube = normalize(light_dir_cube);

    if (h_ro >= 0.0 && h_ex >= 0.0) {
        air_len = t_exit;
    } else if (h_ro < 0.0 && h_ex < 0.0) {
        liquid_len = t_exit;
        liq_t_max = t_exit;
    } else {
        float denom = dot(refr_in, N_liq_base);
        float d_ro = dot(ro - up * h0, N_liq_base);
        float t_plane = (abs(denom) > 1e-4) ? (-d_ro / denom) : (0.5 * t_exit);
        vec3 p_approx = ro + refr_in * clamp(t_plane, 0.0, t_exit);

        vec2 q_ap = vec2(dot(p_approx, t1), dot(p_approx, t2)) / s;
        float r_h_ap;
        vec2 r_grad_ap;
        evalLiquidRipples(q_ap, u_time, r_h_ap, r_grad_ap);
        float h_corr = evalMeniscus(p_approx, s) + r_h_ap * (0.022 * s);
        float max_hit = max(0.0005, t_exit - 0.0005);
        float t_hit = (abs(denom) > 1e-4) ? clamp((h_corr - d_ro) / denom, 0.0005, max_hit) : (0.5 * t_exit);

        vec3 p_surf = ro + refr_in * t_hit;
        vec2 q_surf = vec2(dot(p_surf, t1), dot(p_surf, t2)) / s;
        float r_h_surf;
        vec2 r_grad_surf;
        evalLiquidRipples(q_surf, u_time, r_h_surf, r_grad_surf);

        vec3 N_surf = normalize(
            N_liq_base
            - (t1 * r_grad_surf.x + t2 * r_grad_surf.y) * 0.032
            - evalMeniscusTilt(p_surf, t1, t2, s)
        );

        if (h_ro >= 0.0) {
            // Entering top surface of liquid from air gap
            air_len = t_hit;
            vec3 refr_liq = refract(refr_in, N_surf, 1.0 / liquid_ior);
            if (length(refr_liq) < 0.1) refr_liq = refr_in;
            float t_liq = rayBoxExit(p_surf, refr_liq, s);
            exit_pos = p_surf + refr_liq * t_liq;
            liquid_len = t_liq;
            liq_ro = p_surf;
            liq_rd = refr_liq;
            liq_t_max = t_liq;
            out_dir = refr_liq;

            float ndv_s = clamp(-dot(refr_in, N_surf), 0.0, 1.0);
            float fres_s = 0.02 + 0.98 * pow(max(1.0 - ndv_s, 1e-4), 5.0);
            vec3 H_s = normalize(L_cube - refr_in);
            float spec_s = pow(max(dot(N_surf, H_s), 1e-4), 64.0) * 0.45;
            surf_sheen += vec3(0.85, 0.92, 1.0) * fres_s * 0.55 + vec3(1.0, 0.96, 0.90) * spec_s;
        } else {
            // Looking upward from inside liquid toward underside (Snell's window / TIR)
            liquid_len = t_hit;
            liq_t_max = t_hit;
            vec3 refr_up = refract(refr_in, -N_surf, liquid_ior);
            if (length(refr_up) < 0.1) {
                refr_up = reflect(refr_in, -N_surf);
                float t_tir = rayBoxExit(p_surf, refr_up, s);
                exit_pos = p_surf + refr_up * t_tir;
                liquid_len += t_tir;
                out_dir = refr_up;
                surf_sheen += vec3(0.72, 0.82, 0.98) * 0.34;
            } else {
                float t_air = rayBoxExit(p_surf, refr_up, s);
                exit_pos = p_surf + refr_up * t_air;
                air_len = t_air;
                out_dir = refr_up;
                float f_under = 0.02 + 0.98 * pow(clamp(1.0 - abs(dot(refr_in, N_surf)), 1e-4, 1.0), 5.0);
                surf_sheen += vec3(0.82, 0.90, 1.0) * f_under * 0.40;
            }
        }
    }

    // 5. Analytic micro-bubbles inside the submerged liquid segment
    vec3 bubble_light = vec3(0.0);
    if (liq_t_max > 0.02 * s) {
        float h_min = -s * 1.15;
        float h_max = h0 - 0.14 * s;
        if (h_max > h_min) {
            for (int b = 0; b < 4; b++) {
                float fb = float(b);
                float phase = fract(u_time * (0.14 + 0.03 * fb) + fb * 0.27);
                float env = smoothstep(0.0, 0.18, phase) * smoothstep(1.0, 0.82, phase);
                float r_b = (0.032 + 0.008 * mod(fb, 2.0)) * s * env;
                if (r_b > 0.002 * s) {
                    float ang = fb * 1.57 + u_time * (0.35 + 0.1 * fb);
                    float rad_b = (0.18 + 0.07 * fb) * s;
                    float h_b = mix(h_min, h_max, phase);
                    vec3 b_pos = up * h_b + (t1 * cos(ang) + t2 * sin(ang)) * rad_b;

                    vec3 oc = liq_ro - b_pos;
                    float proj = dot(oc, liq_rd);
                    float disc = proj * proj - (dot(oc, oc) - r_b * r_b);
                    if (disc > 0.0) {
                        float t_b = -proj - sqrt(disc);
                        if (t_b > 0.0 && t_b < liq_t_max) {
                            vec3 N_b = normalize((liq_ro + liq_rd * t_b) - b_pos);
                            float rim = pow(clamp(1.0 - abs(dot(liq_rd, N_b)), 1e-4, 1.0), 2.2);
                            vec3 H_b = normalize(L_cube - liq_rd);
                            float gl = pow(max(dot(N_b, H_b), 1e-4), 36.0) * 1.25;
                            bubble_light += vec3(0.88, 0.95, 1.0) * (rim * 0.55 + gl);
                        }
                    }
                }
            }
        }
    }

    // 6. Exit refraction & Ground-Plane Analytic Intersect in Marker Space
    vec3 N_exit = boxFaceNormal(exit_pos, s);
    float exit_h = dot(exit_pos - up * h0, N_liq_base);
    float exit_ior = (exit_h < 0.0) ? liquid_ior : glass_ior;
    vec3 refr_out = refract(out_dir, -N_exit, exit_ior);
    if (length(refr_out) < 0.1) refr_out = reflect(out_dir, -N_exit);

    vec3 exit_marker = (cube_to_marker * vec4(exit_pos, 1.0)).xyz;
    vec3 dir_marker  = (cube_to_marker * vec4(refr_out, 0.0)).xyz;

    vec2 screen_uv = (v_clip_pos.xy / v_clip_pos.w) * 0.5 + 0.5;
    vec2 refr_uv;

    if (dir_marker.z < -0.01 && exit_marker.z > 0.0) {
        float t_ground = -exit_marker.z / dir_marker.z;
        vec3 hit_marker = exit_marker + dir_marker * min(t_ground, 0.6);
        vec4 hit_clip = marker_to_clip * vec4(hit_marker, 1.0);
        refr_uv = (hit_clip.w > 0.001) ? (hit_clip.xy / hit_clip.w) * 0.5 + 0.5
                                       : screen_uv + dir_marker.xy * 0.04;
    } else {
        refr_uv = screen_uv + dir_marker.xy * 0.04;
    }
    refr_uv = clamp(refr_uv, vec2(0.002), vec2(0.998));

    // Prism dispersion
    float disp_scale = mix(0.0028, 0.0048, clamp(liquid_len / (2.0 * s), 0.0, 1.0));
    vec2 disp_dir = normalize(dir_marker.xy + vec2(1e-4)) * disp_scale;
    float r_sample = texture(bg_tex, clamp(refr_uv + disp_dir, vec2(0.002), vec2(0.998))).r;
    vec2  gb_sample = texture(bg_tex, refr_uv).gb;
    vec3  room_transmitted = vec3(r_sample, gb_sample);

    // 7. Dual-medium volumetric absorption (clear upper glass vs deep liquid core)
    float height_ratio = clamp((dot(ro, up) / (s * 1.7320508)) * 0.5 + 0.5, 0.0, 1.0);
    vec3 deep_violet   = vec3(0.36, 0.06, 0.88);
    vec3 vivid_magenta = vec3(0.96, 0.16, 0.60);
    vec3 liq_tint      = mix(deep_violet, vivid_magenta, height_ratio * 0.85);
    vec3 air_tint      = mix(vec3(0.93, 0.96, 1.0), vec3(0.86, 0.76, 0.98), 0.30);

    float air_frac = clamp(air_len / (2.0 * s), 0.0, 1.5);
    float liq_frac = clamp(liquid_len / (2.0 * s), 0.0, 1.5);
    vec3 air_att = mix(vec3(1.0), air_tint, clamp(air_frac * 0.55, 0.0, 0.55));
    vec3 liq_att = mix(vec3(1.0), liq_tint * 1.15, clamp(0.45 + liq_frac * 0.55, 0.0, 1.0));

    vec3 N_view = normalize((modelview * vec4(N_crowned, 0.0)).xyz);
    vec3 V = normalize(-v_view_pos);
    if (dot(N_view, V) < 0.0) N_view = -N_view;

    vec3 L = normalize(light_view_dir);
    vec3 H = normalize(L + V);
    float NdotL = max(dot(N_view, L), 0.0);

    vec3 medium_tint = (liq_frac > 0.001) ? (air_att * liq_att) : air_att;
    vec3 transmitted = room_transmitted * medium_tint * (1.12 + 0.30 * NdotL);

    // Subtle crisp meniscus contact rim on outer crystal wall
    float hr_rim = h_ro / (0.045 * s);
    float waterline_rim = exp(-(hr_rim * hr_rim));
    surf_sheen += vec3(0.92, 0.88, 1.0) * waterline_rim * (0.22 + 0.28 * NdotL);

    // 8. Internal passing sunlight shafts aligned with refracted light_dir_cube
    vec3 L_in = -L_cube;
    float beam_accum = 0.0;
    vec3 face_axes[3] = vec3[3](
        vec3(sign(L_cube.x), 0.0, 0.0),
        vec3(0.0, sign(L_cube.y), 0.0),
        vec3(0.0, 0.0, sign(L_cube.z))
    );
    for (int f = 0; f < 3; f++) {
        vec3 nf = face_axes[f];
        float f_align = max(dot(nf, L_cube), 0.0);
        if (f_align > 0.05) {
            vec3 b_dir = refract(L_in, nf, 1.0 / liquid_ior);
            if (length(b_dir) < 0.1) b_dir = L_in;
            b_dir = normalize(b_dir);
            vec3 b0 = nf * (0.45 * s);

            float b_liq = (liq_t_max > 0.0)
                ? evalBeamCorridor(liq_ro, liq_rd, liq_t_max, b0, b_dir, s, up, h0, N_liq_base, t1, t2, u_time)
                : 0.0;
            float b_air = (air_len > 0.0)
                ? evalBeamCorridor(ro, refr_in, air_len, b0, b_dir, s, up, h0, N_liq_base, t1, t2, u_time) * 0.45
                : 0.0;
            beam_accum += (b_liq + b_air) * f_align;
        }
    }
    vec3 beam_color = mix(vec3(1.0, 0.90, 0.72), vec3(0.94, 0.62, 1.0), clamp(liq_frac, 0.0, 1.0) * 0.40);
    vec3 raw_beams = beam_color * beam_accum * beam_intensity;
    vec3 internal_beams = raw_beams / (vec3(1.0) + raw_beams * 0.85);

    // 8b. Unseen Virtual Overhead Light Source above the cube (no visible orb inside cube)
    vec3 overhead_dir = normalize(up * 0.85 + L_cube * 0.45);
    float top_shaft_boost = 0.85 + 0.30 * max(dot(N_crowned, overhead_dir), 0.0) * (0.45 + 0.55 * core_pulse) * core_glow_intensity;
    internal_beams *= top_shaft_boost;

    // 9. Environmental Sheen, Iridescent Rims & Controlled Glass Specular Glints
    vec3 R_view = reflect(-V, N_view);
    float sky_gradient = clamp(R_view.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 ambient_refl = mix(vec3(0.18, 0.15, 0.25), vec3(0.92, 0.95, 1.0), sky_gradient);

    float NdotV = max(dot(N_view, V), 0.0);
    float fresnel = 0.04 + 0.96 * pow(clamp(1.0 - NdotV, 1e-4, 1.0), 5.0);

    float irid_phase = fresnel * 1.35 + dot(v_pos / max(s, 1e-4), vec3(0.45, 0.70, 0.55)) + u_time * 0.12;
    vec3 irid_col = 0.5 + 0.5 * cos(6.28318 * (irid_phase + vec3(0.0, 0.33, 0.67)));

    float NdotH = max(dot(N_view, H), 1e-4);
    float spec_patch = pow(NdotH, 72.0) * 0.28;
    float spec_sharp = pow(NdotH, 220.0) * 0.95;
    vec3 spec_raw = vec3(1.0) * (spec_patch + spec_sharp);

    vec3 N_exit_view = normalize((modelview * vec4(N_exit, 0.0)).xyz);
    float NdotH_exit = max(dot(N_exit_view, H), 1e-4);
    spec_raw += vec3(0.92, 0.88, 1.0) * pow(NdotH_exit, 72.0) * 0.22;
    vec3 spec_white = spec_raw / (vec3(1.0) + spec_raw * 0.75);

    vec3 interior = transmitted + surf_sheen + bubble_light + internal_beams;
    vec3 crystal_body = mix(interior, ambient_refl, fresnel) + spec_white + irid_col * fresnel * iridescence_strength * 0.65;

    // 10. Anti-Aliased Razor Wireframe, Edge Glints & Halo Bloom
    vec3 d = abs(v_pos / s);
    vec3 fw = fwidth(d);
    vec3 border_width = max(vec3(0.055), fw * 1.8);
    vec3 edge_step = smoothstep(vec3(1.0) - border_width - fw, vec3(1.0) - border_width + fw, d);
    float is_edge = clamp(edge_step.x * edge_step.y + edge_step.y * edge_step.z + edge_step.z * edge_step.x, 0.0, 1.0);

    float metal_shine = pow(max(1e-4, dot(reflect(-L, N_view), V)), 24.0);
    vec3 chrome_base = mix(vec3(0.62, 0.65, 0.72), vec3(1.0), metal_shine);
    vec3 chrome = mix(chrome_base, irid_col * 1.15, iridescence_strength * 0.55);

    float corner_prox = smoothstep(0.55, 0.98, max(abs(f_uv.x), abs(f_uv.y)));
    float edge_glint = is_edge * pow(NdotH, 64.0);
    float star_glint_raw = (pow(NdotH, 128.0) * 0.35 + edge_glint * 0.75) * (0.45 + 0.55 * corner_prox);
    float star_glint = star_glint_raw / (1.0 + star_glint_raw * 0.65);
    vec3 halo_bloom = mix(vec3(0.85, 0.92, 1.0), irid_col, 0.35) * (pow(NdotH, 28.0) * 0.12);

    vec3 final_rgb = mix(crystal_body, chrome, is_edge) + vec3(1.0, 0.98, 0.95) * star_glint + halo_bloom;

    float highlight_strength = clamp(max(spec_white.r, max(spec_white.g, spec_white.b)) + star_glint * 0.45, 0.0, 1.0);
    float base_alpha = mix(0.76 + fresnel * 0.24, 1.0, is_edge);
    float final_alpha = clamp(base_alpha + highlight_strength * 0.35, 0.0, 1.0) * wake_crystal;

    color = vec4(clamp(final_rgb, 0.0, 1.0), final_alpha);
}"""

# --- Ground Shadow & Physical Sunlight Caustics Shaders ---
SHADOW_VS = """#version 330
layout(location=0) in vec3 pos;
out vec2 v_local_pos;
uniform mat4 projection; uniform mat4 modelview;

void main() {
    v_local_pos = pos.xy;
    gl_Position = projection * modelview * vec4(pos, 1.0);
}"""

SHADOW_FS = """#version 330
in vec2 v_local_pos;
out vec4 fragColor;

uniform vec3 light_dir;
uniform mat3 cube_rot;
uniform float hover_z;
uniform float spin_angle;
uniform float s;
uniform float scale_mult;
uniform float quad_fade_radius;
uniform float u_time;
uniform float caustic_dispersion;
uniform float caustic_intensity;
uniform float wake_ground;
uniform float core_pulse;

#define PI 3.14159265359

float getHexBoundary(float theta, float base_r) {
    float angle = mod(theta + PI / 6.0, PI / 3.0) - PI / 6.0;
    return base_r / max(cos(angle), 0.5);
}

float evalFaceCaustic(vec2 q, float thread_w, float time) {
    float qr_raw = length(q);
    float qr = max(qr_raw, 1e-4);
    float qa = (qr_raw > 1e-4) ? atan(q.y, q.x) : 0.0;
    float w1 = sin(dot(q, vec2(4.2, 2.8)) - time * 3.2);
    float w2 = sin(dot(q, vec2(-3.1, 4.7)) + time * 2.5);
    float w3 = sin(qr * 6.5 - time * 3.8 + 2.0 * cos(qa * 3.0 + time * 1.4));
    float ripple = w1 * 0.45 + w2 * 0.35 + w3 * 0.30;

    // Asymmetric curved caustic filaments inside the projected face wedge
    float f1 = abs(q.x * 0.85 + q.y * 0.45 - 0.18 * ripple - 0.15);
    float f2 = abs(qr - (0.58 + 0.18 * cos(qa * 2.0 + time * 0.9) + 0.08 * ripple));
    float c1 = thread_w / (f1 + thread_w);
    float c2 = (thread_w * 1.2) / (f2 + thread_w * 1.2);

    float bright = 0.78 + 0.32 * clamp(0.5 + 0.5 * w3, 0.0, 1.0);
    return (c1 * 0.75 + c2 * 0.85 + c1 * c2 * 1.15) * bright;
}

void main() {
    // 1. Boundary fade & wake-up outward bloom
    float r_ground = length(v_local_pos);
    float ground_fade = smoothstep(quad_fade_radius, quad_fade_radius * 0.45, r_ground);
    if (ground_fade <= 0.0) discard;

    float bloom_r = mix(0.012, quad_fade_radius * 1.18, wake_ground);
    float wake_mask = smoothstep(bloom_r, bloom_r * 0.32, r_ground);
    float wake_ring = exp(-pow((r_ground - bloom_r * 0.72) / 0.014, 2.0)) * (1.0 - wake_ground) * 0.85;

    // 2. Light projection center & effective scaled half-extent
    float s_eff = s * max(scale_mult, 0.1);
    float cube_center_h = hover_z + s_eff * 1.7320508;
    vec3 L = normalize(light_dir);
    vec2 shadow_center = -L.xy * (cube_center_h / max(L.z, 0.35));

    vec2 p = v_local_pos - shadow_center;
    float r = length(p);
    float theta = ((r > 1e-4) ? atan(p.y, p.x) : 0.0) - spin_angle;

    // 3. Soft Shadow Base
    float hex_base_r = s_eff * 1.22 + hover_z * 0.62;
    float hex_limit = getHexBoundary(theta, hex_base_r);
    float penumbra = 0.008 + hover_z * 0.42;
    float hex_ambient = smoothstep(hex_limit + penumbra, hex_limit - penumbra, r);

    // 4. Asymmetrical Per-Face Caustics (Refracted Wedges + Reflected Flares)
    vec3 face_normals[6] = vec3[6](
        vec3( 1.0,  0.0,  0.0), vec3(-1.0,  0.0,  0.0),
        vec3( 0.0,  1.0,  0.0), vec3( 0.0, -1.0,  0.0),
        vec3( 0.0,  0.0,  1.0), vec3( 0.0,  0.0, -1.0)
    );
    vec3 face_tints[6] = vec3[6](
        vec3(0.32, 0.24, 0.96), vec3(0.76, 0.22, 0.92),
        vec3(0.94, 0.26, 0.62), vec3(0.28, 0.62, 0.98),
        vec3(0.58, 0.22, 0.94), vec3(0.88, 0.42, 0.82)
    );

    float thread_w = 0.08 + hover_z * 4.5;
    float height_focus = 1.0 / (1.0 + hover_z * 36.0);
    vec2 disp_vec = normalize(L.xy + vec2(1e-4)) * (caustic_dispersion * (12.0 + hover_z * 180.0));

    vec3 refr_accum = vec3(0.0);
    vec3 refl_accum = vec3(0.0);
    vec3 wash_accum = vec3(0.0);

    for (int f = 0; f < 6; f++) {
        vec3 n_loc = face_normals[f];
        vec3 u_loc = (abs(n_loc.z) < 0.5)
            ? normalize(cross(vec3(0.0, 0.0, 1.0), n_loc))
            : vec3(1.0, 0.0, 0.0);
        vec3 v_loc = cross(n_loc, u_loc);

        vec3 n_m = cube_rot * n_loc;
        float ndotl = dot(n_m, L);
        if (ndotl <= 0.02) continue;

        vec3 u_m = cube_rot * u_loc;
        vec3 v_m = cube_rot * v_loc;
        vec3 face_center = vec3(0.0, 0.0, cube_center_h) + n_m * s_eff;

        // A) Refracted caustic wedge onto table plane z = 0
        vec3 refr_dir = refract(-L, n_m, 1.0 / 1.38);
        if (length(refr_dir) < 0.1) refr_dir = -L;
        if (refr_dir.z < -0.05) {
            float t_hit = -face_center.z / refr_dir.z;
            vec2 hit_xy = face_center.xy + refr_dir.xy * t_hit;
            vec2 d_p = v_local_pos - hit_xy;

            vec2 gu = u_m.xy - refr_dir.xy * (u_m.z / refr_dir.z);
            vec2 gv = v_m.xy - refr_dir.xy * (v_m.z / refr_dir.z);
            float det = gu.x * gv.y - gu.y * gv.x;
            float det_sign = (det >= 0.0) ? 1.0 : -1.0;
            float inv_det = det_sign / max(abs(det), 1e-4);
            vec2 face_uv = vec2(d_p.x * gv.y - d_p.y * gv.x, gu.x * d_p.y - gu.y * d_p.x) * inv_det;
            vec2 q_f = face_uv / max(s_eff, 1e-4);

            float spread = 1.06 + hover_z * 14.0;
            float edge_soft = 0.16 + hover_z * 12.0;
            float box_dist = max(abs(q_f.x), abs(q_f.y));
            float wedge_mask = smoothstep(spread + edge_soft, spread - edge_soft, box_dist);

            if (wedge_mask > 0.001) {
                float c_r = evalFaceCaustic(q_f - disp_vec, thread_w, u_time);
                float c_g = evalFaceCaustic(q_f,            thread_w, u_time);
                float c_b = evalFaceCaustic(q_f + disp_vec, thread_w, u_time);
                vec3 c_rgb = vec3(c_r, c_g, c_b);

                float face_weight = pow(ndotl, 0.85) * wedge_mask;
                refr_accum += c_rgb * mix(vec3(1.0, 0.96, 0.88), face_tints[f], 0.38) * face_weight;
                wash_accum += face_tints[f] * face_weight * 0.45;
            }
        }

        // B) Softer reflected flare onto table plane z = 0
        vec3 refl_dir = reflect(-L, n_m);
        if (refl_dir.z < -0.04) {
            float t_refl = -face_center.z / refl_dir.z;
            vec2 refl_hit = face_center.xy + refl_dir.xy * t_refl;
            vec2 d_r = v_local_pos - refl_hit;

            vec2 r_fwd = normalize(refl_dir.xy + vec2(1e-4));
            vec2 r_side = vec2(-r_fwd.y, r_fwd.x);
            float along = dot(d_r, r_fwd) / (s_eff * (1.75 + hover_z * 16.0));
            float across = dot(d_r, r_side) / (s_eff * (0.95 + hover_z * 10.0));
            float flare = exp(-(along * along * 1.4 + across * across * 2.3));

            float refl_weight = ndotl * pow(1.0 - ndotl * 0.6, 1.4) * smoothstep(-0.04, -0.35, refl_dir.z);
            refl_accum += mix(vec3(0.95, 0.92, 1.0), face_tints[f], 0.35) * flare * refl_weight * 0.65;
        }
    }

    vec3 raw_caustics = (refr_accum * 0.90 + refl_accum) * height_focus * caustic_intensity;
    vec3 caustics = raw_caustics / (vec3(1.0) + raw_caustics * 0.62);

    // 5. Synchronized Ground Light Ripples & Core Ground Glow
    float ripple_r = length(v_local_pos - shadow_center * 0.45);
    float ripple_wave = 0.5 + 0.5 * sin(ripple_r * 115.0 - u_time * 3.4);
    float ripple_env = exp(-ripple_r / (s_eff * 2.5 + hover_z * 1.8)) * (0.30 + 0.70 * core_pulse);
    float ground_ripple = pow(ripple_wave, 3.0) * ripple_env * 0.28;

    float glow_n = r_ground / (s_eff * 1.35 + hover_z * 0.85);
    float center_glow = exp(-(glow_n * glow_n)) * (0.28 + 0.45 * core_pulse) * height_focus;
    vec3 core_ground_tint = mix(vec3(0.45, 0.22, 0.95), vec3(0.30, 0.85, 1.0), core_pulse * 0.45);

    // 6. Contact Ambient Occlusion directly beneath the lowest tip
    float tip_radius = 0.005 + hover_z * 0.22;
    float tip_n = r_ground / tip_radius;
    float contact_ao = exp(-(tip_n * tip_n)) * clamp(1.0 - hover_z * 32.0, 0.0, 0.85);

    // 7. Optical Composite
    vec3 shadow_dark = vec3(0.03, 0.02, 0.05);
    vec3 composite = mix(shadow_dark, wash_accum * 0.75, clamp(length(wash_accum), 0.0, 1.0));
    composite = mix(composite, vec3(0.01), contact_ao * 0.85);
    composite += caustics;
    composite += core_ground_tint * (ground_ripple + center_glow + wake_ring);
    composite = clamp(composite, 0.0, 0.98);

    float light_alpha = length(caustics) * 0.26 + (ground_ripple + center_glow + wake_ring) * 0.42;
    float total_alpha = (hex_ambient * 0.30 + contact_ao * 0.58 + light_alpha) * ground_fade * wake_mask;
    total_alpha = clamp(total_alpha, 0.0, 0.90);

    fragColor = vec4(composite, total_alpha);
}"""

# --- Sparse Upward-Drifting Ambient Dust Motes ---
MOTE_VS = """#version 330
layout(location=0) in vec2 quad_pos;
out vec2 v_uv;
out float v_alpha;
out vec3 v_tint;

uniform mat4 projection;
uniform mat4 modelview;
uniform float u_time;
uniform float s;
uniform float hover_z;
uniform float wake_ground;
uniform float core_pulse;

float hash11(float p) {
    p = fract(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

void main() {
    float id = float(gl_InstanceID);
    float r1 = hash11(id + 1.13);
    float r2 = hash11(id + 7.41);
    float r3 = hash11(id + 19.77);

    float speed = 0.085 + 0.065 * r1;
    float phase = fract(u_time * speed + r2);
    float env = smoothstep(0.0, 0.22, phase) * smoothstep(1.0, 0.72, phase);

    float height = mix(0.002, hover_z + s * 2.1, phase);
    float angle = r3 * 6.2831853 + u_time * (0.22 + 0.18 * r1) + phase * 1.4;
    float rad = s * (0.75 + 1.85 * r2) * (1.0 + 0.28 * phase);

    vec3 pos_marker = vec3(cos(angle) * rad, sin(angle) * rad, height);
    vec4 view_center = modelview * vec4(pos_marker, 1.0);

    float mote_size = s * (0.045 + 0.035 * r1) * (0.7 + 0.3 * sin(u_time * 2.5 + id));
    view_center.xy += quad_pos * mote_size;

    gl_Position = projection * view_center;
    v_uv = quad_pos;
    v_alpha = env * (0.18 + 0.16 * core_pulse) * wake_ground;
    v_tint = mix(vec3(0.65, 0.88, 1.0), vec3(0.92, 0.65, 1.0), r3);
}"""

MOTE_FS = """#version 330
in vec2 v_uv;
in float v_alpha;
in vec3 v_tint;
out vec4 fragColor;

void main() {
    float r2 = dot(v_uv, v_uv);
    if (r2 > 1.0) discard;
    float soft = exp(-r2 * 4.5);
    fragColor = vec4(v_tint, soft * v_alpha);
}"""

