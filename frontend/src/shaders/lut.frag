#version 300 es
precision highp float;
precision highp sampler3D;

uniform sampler2D u_source;
uniform sampler3D u_lut;
uniform float u_mix;

in vec2 v_uv;
out vec4 fragColor;

void main() {
    vec3 src = texture(u_source, v_uv).rgb;
    // WebGL2 with LINEAR filtering on the 3D texture does trilinear interpolation for us.
    // CLAMP_TO_EDGE on all axes makes out-of-gamut input snap to the LUT boundary.
    vec3 graded = texture(u_lut, src).rgb;
    fragColor = vec4(mix(src, graded, u_mix), 1.0);
}
