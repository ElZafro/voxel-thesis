#version 460

layout(location = 0) in vec4 v_color;
layout(location = 1) in vec2 v_tex_coords;

layout(location = 0) out vec4 f_color;

layout(binding = 0, set = 0) uniform sampler2D font_texture;

layout(push_constant) uniform PushConstants { vec2 screen_size; }
push_constants;

vec3 srgb_from_linear(vec3 linear) {
  bvec3 cutoff = lessThan(linear, vec3(0.0031308));
  vec3 lower = linear * vec3(12.92);
  vec3 higher = vec3(1.055) * pow(linear, vec3(1. / 2.4)) - vec3(0.055);
  return mix(higher, lower, vec3(cutoff));
}

vec4 srgba_from_linear(vec4 linear) {
  return vec4(srgb_from_linear(linear.rgb), linear.a);
}

void main() {
  vec4 texture_color = srgba_from_linear(texture(font_texture, v_tex_coords));
  f_color = v_color * texture_color;
}
