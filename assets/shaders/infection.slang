shader_type post;
render_mode standard;

uniform float infection = 0.0;
uniform float pulse = 0.0;
uniform float vein_scale = 3.2;
uniform float vein_width = 0.055;
uniform float aberration = 0.0042;
uniform float contrast = 0.22;
uniform float saturation_drop = 0.44;
uniform float vignette = 0.4;
uniform float pulse_darkening = 0.24;
uniform float pulse_glow = 0.55;
uniform float sick_tint_amount = 0.65;
uniform vec3 vein_color = vec3(0.58, 0.05, 0.13);
uniform vec3 vein_hot = vec3(1.0, 0.25, 0.32);
uniform vec3 sick_tint = vec3(0.9, 1.02, 0.8);

float hash21(float2 p) {
    return frac(sin(dot(p, float2(127.1, 311.7))) * 43758.5453);
}

float vnoise2(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + float2(1.0, 0.0));
    float c = hash21(i + float2(0.0, 1.0));
    float d = hash21(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float fbm2(float2 p) {
    float n = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
        n += vnoise2(p) * a;
        p = p * 2.03 + float2(1.7, 4.1);
        a *= 0.5;
    }
    return n;
}

void post_process(inout vec4 color, in Screen s) {
    float inf = saturate(infection);
    if (inf < 0.001) {
        color = float4(color.rgb, 1.0);
        return;
    }
    float aspect = s.size.x / max(s.size.y, 1.0);
    float2 uvc = clamp(s.uv, float2(0.001, 0.001), float2(0.999, 0.999));
    float2 centered = s.uv - 0.5;
    float radial = length(centered * float2(aspect, 1.0));
    float pulseAmt = saturate(pulse);
    float ab = aberration * inf * (0.45 + 0.85 * pulseAmt) * (0.35 + radial * 1.9);
    float3 base = screen_color(uvc).rgb;
    float r = screen_color(clamp(uvc + centered * ab, float2(0.001, 0.001), float2(0.999, 0.999))).r;
    float b = screen_color(clamp(uvc - centered * ab, float2(0.001, 0.001), float2(0.999, 0.999))).b;
    float3 col = float3(r, base.g, b);
    float2 p = float2((s.uv.x - 0.5) * aspect, s.uv.y - 0.5);
    float rscale = length(p);
    float boundary = mix(0.82, 0.06, inf);
    float zone = smoothstep(boundary - 0.08, boundary + 0.16, rscale);
    float t = TIME * 0.22;
    float2 q = p * vein_scale;
    float w1 = fbm2(q * 0.8 + float2(t * 0.3, -t * 0.2));
    float w2 = fbm2(q * 0.8 + float2(5.2, 1.3) - float2(t * 0.18, t * 0.26));
    float2 warp = q + float2(w1, w2) * 1.15;
    float n1 = fbm2(warp * 1.6 + float2(0.0, t * 0.4));
    float n2 = fbm2(warp * 2.4 + float2(3.7, 8.1));
    float ridge = abs(n1 * 1.3 - n2 * 1.02 - 0.12);
    float vein = 1.0 - smoothstep(0.0, vein_width, ridge);
    vein = pow(vein, 2.15);
    float source = fbm2(q * 4.2 + float2(0.0, t * 0.15));
    float speck = smoothstep(0.63, 0.82, source) * zone;
    float veinFade = zone * inf;
    col = mix(col, col * vein_color * 2.4 + float3(0.025, 0.0, 0.0), vein * veinFade * 0.68);
    col += vein_color * vein * veinFade * (0.25 + 0.45 * pulseAmt) * pulse_glow;
    col += vein_hot * pow(vein, 2.6) * veinFade * pulseAmt * pulse_glow * 0.6;
    col = mix(col, col * float3(0.45, 0.08, 0.1), speck * veinFade * 0.42);
    col *= mix(float3(1.0, 1.0, 1.0), sick_tint, inf * sick_tint_amount);
    float lum = dot(col, float3(0.2126, 0.7152, 0.0722));
    col = mix(float3(lum, lum, lum), col, 1.0 - saturation_drop * inf);
    col = (col - 0.5) * (1.0 + contrast * inf) + 0.5;
    float vig = smoothstep(0.28, 0.95, length(centered * float2(aspect * 0.85, 1.0)));
    col *= 1.0 - clamp(vignette * inf * vig * (0.8 + 0.35 * pulseAmt), 0.0, 0.85);
    col *= 1.0 - pulse_darkening * inf * pulseAmt * smoothstep(0.2, 0.85, length(centered * float2(aspect, 1.0)));
    col *= 1.0 + 0.025 * inf * sin(TIME * 39.0 + s.uv.y * 11.0);
    color = float4(saturate(col), 1.0);
}
