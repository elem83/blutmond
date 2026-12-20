shader_type spatial;
render_mode standard;

uniform vec3 color : color = vec3(1.0, 0.35, 0.08);
uniform float strength = 2.5;
uniform float pulse_speed = 3.0;

void surface(inout Surface s, in Fragment f) {
    float pulse = 0.65 + 0.35 * sin(TIME * pulse_speed);
    s.albedo = color * 0.15;
    s.roughness = 0.35;
    s.emission += color * strength * pulse;
}
