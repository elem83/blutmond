shader_type spatial;
render_mode standard;

uniform float infection = 0.0;
uniform float pulse = 0.0;
uniform float displacement = 0.075;
uniform float vein_scale = 3.4;
uniform float vein_width = 0.06;
uniform float emission_power = 2.0;
uniform float gloss = 0.72;
uniform vec3 base_color = vec3(0.035, 0.012, 0.025);
uniform vec3 vein_color = vec3(0.85, 0.08, 0.22);
uniform vec3 hot_color = vec3(1.0, 0.32, 0.42);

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

float fbm(float3 p) {
    float n = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
        n += vnoise(p) * a;
        p *= 2.04;
        a *= 0.5;
    }
    return n;
}

void vertex(inout Vertex v) {
    float3 n = length(v.normal) > 1e-5 ? normalize(v.normal) : float3(0.0, 1.0, 0.0);
    float inf = saturate(infection);
    float t = TIME;
    float swell = sin(t * 1.6 + v.local_pos.y * 5.0 + v.local_pos.x * 3.5) * 0.55;
    swell += sin(t * 2.7 + v.local_pos.z * 7.0 + v.local_pos.y * 2.0) * 0.3;
    float pulseWave = pulse * inf * 0.9;
    v.world_pos += n * (swell * displacement * (0.35 + 0.65 * inf) + pulseWave * displacement);
    v.world_pos.y += sin(t * 1.1 + v.local_pos.x * 2.5) * displacement * 0.25 * (0.3 + 0.7 * inf);
    float3 bent = n + float3(sin(t * 1.7 + v.local_pos.y * 4.0), 0.0, cos(t * 1.3 + v.local_pos.x * 3.0)) * 0.22 * inf;
    v.normal = normalize(bent);
}

void surface(inout Surface s, in Fragment f) {
    float3 n = length(f.normal) > 1e-5 ? normalize(f.normal) : float3(0.0, 1.0, 0.0);
    float3 v = length(f.view_dir) > 1e-5 ? normalize(f.view_dir) : float3(0.0, 0.0, 1.0);
    float inf = saturate(infection);
    float pulseAmt = saturate(pulse);
    float3 p = f.world_pos * vein_scale;
    float t = TIME;
    float warp = fbm(p * 0.85 + float3(0.0, -t * 0.16, t * 0.1));
    float n1 = fbm(p + float3(warp * 1.5, -t * 0.2, warp * 0.8));
    float n2 = fbm(p * 2.15 - float3(t * 0.14, warp * 1.1, -t * 0.12));
    float ridge = abs(n1 * 1.28 - n2 * 1.02 - 0.12);
    float vein = pow(1.0 - smoothstep(0.0, vein_width, ridge), 2.2);
    float cells = fbm(p * 3.6 + float3(0.0, t * 0.08, 0.0));
    float flesh = smoothstep(0.2, 0.8, cells);
    float fres = pow(1.0 - saturate(dot(n, v)), 2.8);
    float3 base = mix(base_color * 0.55, base_color * 1.65, flesh * 0.75 + n1 * 0.35);
    base = mix(base, vein_color * 0.5, vein * 0.35);
    s.albedo = base;
    s.metalness = 0.08;
    s.roughness = mix(0.34, 0.13, vein * 0.7 + gloss * 0.25);
    s.clearcoat = gloss;
    s.clearcoat_roughness = 0.06;
    float bump = sin(f.world_pos.y * 17.0 + t * 2.2) * 0.12 * inf;
    s.normal = normalize(n + float3(bump, bump * 0.6, -bump * 0.8));
    float pulseWave = 0.55 + 0.45 * pulseAmt;
    float3 glow = vein_color * vein * (0.35 + 0.65 * inf) * emission_power * pulseWave;
    glow += hot_color * pow(vein, 2.4) * pulseAmt * inf * emission_power * 0.85;
    glow += vein_color * fres * (0.2 + 0.55 * inf) * emission_power * 0.65;
    glow += vein_color * flesh * smoothstep(0.55, 0.9, n1) * 0.12 * inf * emission_power;
    s.emission = glow;
    s.alpha = 1.0;
}
