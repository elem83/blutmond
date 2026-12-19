shader_type spatial;
render_mode standard;

uniform float glitch_amount = 0.05;
uniform float slice_density = 8.0;
uniform float glitch_rate = 8.0;
uniform float scan_density = 22.0;
uniform float scan_speed = 1.1;
uniform float wobble = 0.016;
uniform float emission_power = 0.72;
uniform float flicker = 0.16;
uniform float cutoff = 0.34;
uniform vec3 color_a = vec3(0.05, 0.72, 1.0);
uniform vec3 color_b = vec3(0.95, 0.14, 0.58);

float hash31(float3 p) {
    return frac(sin(dot(p, float3(127.1, 311.7, 74.7))) * 43758.5453);
}

float vnoise(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    return lerp(
        lerp(lerp(hash31(i + float3(0.0, 0.0, 0.0)), hash31(i + float3(1.0, 0.0, 0.0)), f.x),
             lerp(hash31(i + float3(0.0, 1.0, 0.0)), hash31(i + float3(1.0, 1.0, 0.0)), f.x), f.y),
        lerp(lerp(hash31(i + float3(0.0, 0.0, 1.0)), hash31(i + float3(1.0, 0.0, 1.0)), f.x),
             lerp(hash31(i + float3(0.0, 1.0, 1.0)), hash31(i + float3(1.0, 1.0, 1.0)), f.x), f.y),
        f.z);
}

float scan_band(float3 p) {
    return frac(p.y * scan_density - TIME * scan_speed);
}

void vertex(inout Vertex v) {
    float3 n = length(v.normal) > 1e-5 ? normalize(v.normal) : float3(0.0, 1.0, 0.0);
    float t = TIME;
    float slice = floor(v.local_pos.y * slice_density);
    float tick = floor(t * glitch_rate);
    float h = hash31(float3(slice, tick, 7.0));
    float pulse = step(0.72, h);
    float jitter = (hash31(float3(slice, tick, 19.0)) - 0.5) * 2.0;
    v.world_pos.x += jitter * glitch_amount * (0.2 + pulse * 2.0);
    v.world_pos.z += (hash31(float3(slice, tick, 31.0)) - 0.5) * glitch_amount * 0.6;
    v.world_pos += n * (sin(t * 2.2 + v.local_pos.y * 8.0 + v.local_pos.x * 5.0) * wobble);
    v.world_pos.y += sin(t * 1.3 + v.local_pos.x * 3.0) * wobble * 0.4;
    v.normal = normalize(n + float3(sin(t * 1.8 + v.local_pos.y * 5.0), 0.0, cos(t * 1.4 + v.local_pos.x * 4.0)) * 0.14);
}

void alpha(inout Alpha a, Fragment f) {
    float band = scan_band(f.world_pos);
    float nz = vnoise(f.world_pos * 5.0 + float3(TIME * 0.35, 0.0, TIME * 0.18));
    float tick = floor(TIME * glitch_rate);
    float slice = floor(f.world_pos.y * slice_density);
    float glitchHole = step(0.84, hash31(float3(slice, tick, 5.0)));
    float lineGap = step(0.9, band) * step(0.2, glitchHole);
    float noiseHole = step(0.72, nz) * step(0.35, step(0.55, hash31(float3(slice, tick, 11.0))));
    a.alpha = (lineGap > 0.5 || noiseHole > 0.5) ? 0.0 : 1.0;
}

void surface(inout Surface s, in Fragment f) {
    float3 n = length(f.normal) > 1e-5 ? normalize(f.normal) : float3(0.0, 1.0, 0.0);
    float3 v = length(f.view_dir) > 1e-5 ? normalize(f.view_dir) : float3(0.0, 0.0, 1.0);
    float band = scan_band(f.world_pos);
    float line = smoothstep(0.78, 0.94, band) * (1.0 - smoothstep(0.94, 1.0, band));
    float nz = vnoise(f.world_pos * 8.0 + float3(TIME * 0.3, 0.0, 0.0));
    float fres = pow(1.0 - saturate(dot(n, v)), 2.4);
    float flick = 1.0 - flicker * (0.5 + 0.5 * sin(TIME * 43.0 + f.world_pos.y * 17.0));
    float3 tint = mix(color_a, color_b, saturate(band * 0.8 + nz * 0.4));
    s.albedo = tint * 0.24;
    s.roughness = 0.13;
    s.metalness = 0.62;
    s.clearcoat = 0.78;
    s.clearcoat_roughness = 0.06;
    s.normal = n;
    s.emission = tint * (fres * 1.0 + band * 0.09 + line * 0.72 + nz * 0.12) * emission_power * flick;
    s.alpha = 1.0;
}
