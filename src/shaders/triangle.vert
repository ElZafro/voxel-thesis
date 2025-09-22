#version 450

layout(location = 0) out vec4 outColor;

layout(location = 0) in vec2 pos;
layout(location = 1) in vec3 color;

void main() {

    gl_Position = vec4(pos,0.0, 1.0);
    outColor = vec4(color, 0.4);
}