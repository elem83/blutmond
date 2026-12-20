shader_type spatial;
render_mode standard;

uniform float auto_animate = 1.0;
uniform float auto_speed = 0.18;
uniform float phase = 0.15;
uniform float dissolve_amount = 0.0;
uniform float directionality = 0.62;
uniform float noise_scale = 30.0;
uniform float noise_power = 1.4;
uniform float core_width = 0.006;
uniform float halo_width = 0.22;
uniform float displacement = 0.055;
uniform float emission_power = 3.0;
uniform float metallic_amount = 0.82;
uniform float roughness_amount = 0.24;
uniform vec3 core_color : color = vec3(8.0, 10.0, 12.0);
uniform vec3 halo_color : color = vec3(0.15, 1.1, 3.5);

float hash31(float3 p) {
    p = frac(p * 0.3183099 + float3(0.71, 0.113, 0.419));
    p *= 17.0;
    return frac(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float vnoise(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(hash31(i + float3(0.0, 0.0, 0.0)), hash31(i + float3(1.0, 0.0, 0.0)), f.x),
            mix(hash31(i + float3(0.0, 1.0, 0.0)), hash31(i + float3(1.0, 1.0, 0.0)), f.x), f.y),
        mix(mix(hash31(i + float3(0.0, 0.0, 1.0)), hash31(i + float3(1.0, 0.0, 1.0)), f.x),
            mix(hash31(i + float3(0.0, 1.0, 1.0)), hash31(i + float3(1.0, 1.0, 1.0)), f.x), f.y),
        f.z);
}

float fbm(float3 p) {
    float n = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; i++) {
        n += vnoise(p) * amp;
        p *= 2.07;
        amp *= 0.5;
    }
    return n;
}

float sweep_amount() {
    float t = frac(TIME * auto_speed + phase);
    float pingpong = 1.0 - abs(t * 2.0 - 1.0);
    pingpong = pingpong * pingpong * (3.0 - 2.0 * pingpong);
    return mix(dissolve_amount, pingpong, saturate(auto_animate));
}

float sweep_mask(float3 p) {
    float n = fbm(p * noise_scale * 0.08);
    n = pow(clamp(n, 0.0, 1.0), noise_power);
    float directional = clamp(p.y * 0.35 + 0.5, 0.0, 1.0);
    return mix(n, directional * 0.55 + n * 0.45, directionality);
}

void vertex(inout Vertex v) {
    float d = sweep_amount();
    float mask = sweep_mask(v.world_pos);
    float dist = mask - d;
    if (dist > 0.0 && dist < halo_width) {
        float t = 1.0 - dist / halo_width;
        t = t * t * t;
        float detail = smoothstep(-0.95, -0.7, v.world_pos.y);
        float3 n = length(v.normal) > 1e-5 ? normalize(v.normal) : float3(0.0, 1.0, 0.0);
        v.world_pos += n * t * displacement * detail;
    }
}

void alpha(inout Alpha a, Fragment f) {
    float d = sweep_amount();
    float mask = sweep_mask(f.world_pos);
    float detail = smoothstep(-0.99, -0.72, f.world_pos.y);
    a.alpha = (detail < 0.01 || mask >= d) ? 1.0 : 0.0;
}

void surface(inout Surface s, in Fragment f) {
    float d = sweep_amount();
    float mask = sweep_mask(f.world_pos);
    float dist = mask - d;
    float3 n = length(f.normal) > 1e-5 ? normalize(f.normal) : float3(0.0, 1.0, 0.0);
    float3 v = length(f.view_dir) > 1e-5 ? normalize(f.view_dir) : float3(0.0, 0.0, 1.0);
    float detail = smoothstep(-0.97, -0.72, f.world_pos.y);
    float active = smoothstep(-0.04, halo_width * 0.35, dist);
    active = mix(1.0, active, detail);
    float core = 1.0 - smoothstep(0.0, core_width, abs(dist));
    core = pow(core, 0.25);
    float halo = 1.0 - smoothstep(0.0, halo_width, abs(dist));
    halo = pow(halo, 3.0);
    float fres = pow(1.0 - saturate(dot(n, v)), 3.0);
    float flicker = 0.88 + 0.12 * sin(TIME * 53.0 + f.world_pos.y * 8.0);
    float3 dark = s.albedo * 0.18 + float3(0.008, 0.012, 0.02);
    s.albedo = mix(dark, s.albedo * 0.72, active);
    float activeRough = mix(0.62, mix(roughness_amount, s.roughness * 0.72, 0.35), active);
    float activeMetal = mix(0.3, saturate(s.metalness * 0.85 + fres * 0.12), active);
    s.roughness = mix(s.roughness, activeRough, detail);
    s.metalness = mix(s.metalness, activeMetal, detail);
    float3 emission = halo_color * halo * halo * emission_power;
    emission += core_color * core * emission_power * 0.5;
    emission += halo_color * fres * halo * emission_power * 0.9;
    emission *= flicker * mix(0.008, 1.0, detail);
    s.roughness = mix(s.roughness, s.roughness, active);
    s.emission += emission;
}
