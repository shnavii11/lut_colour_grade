/**
 * Apply a 3D LUT to a source image via a WebGL2 fragment shader.
 *
 * The backend hands us the LUT as a `size × size² × 3` PNG atlas where the
 * bytes happen to be in exactly the (B-major, G-mid, R-minor) order that
 * `gl.texImage3D` expects when called with `(width=size, height=size, depth=size)`.
 * Because of that, we never have to unpack the bytes — we just feed them
 * straight into a 3D texture and let hardware trilinear filtering do the work.
 */

import vertSrc from "../shaders/lut.vert?raw";
import fragSrc from "../shaders/lut.frag?raw";

export type LutRenderer = {
  setSource: (img: HTMLImageElement | HTMLCanvasElement) => void;
  setLut: (atlas: HTMLImageElement, size: number) => void;
  setMix: (mix: number) => void;
  resize: (w: number, h: number) => void;
  render: () => void;
  dispose: () => void;
};

function getWebGL2(canvas: HTMLCanvasElement): WebGL2RenderingContext {
  const ctx = canvas.getContext("webgl2", { premultipliedAlpha: false });
  if (!ctx) throw new Error("WebGL2 is required and not available in this browser.");
  return ctx;
}

function nonNull<T>(value: T | null, what: string): T {
  if (value === null) throw new Error(`${what} returned null`);
  return value;
}

function compile(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const shader = nonNull(gl.createShader(type), "createShader");
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`Shader compile failed: ${log}`);
  }
  return shader;
}

function link(gl: WebGL2RenderingContext, vs: WebGLShader, fs: WebGLShader): WebGLProgram {
  const program = nonNull(gl.createProgram(), "createProgram");
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(program);
    gl.deleteProgram(program);
    throw new Error(`Program link failed: ${log}`);
  }
  return program;
}

export function createLutRenderer(canvas: HTMLCanvasElement): LutRenderer {
  const gl = getWebGL2(canvas);

  const vs = compile(gl, gl.VERTEX_SHADER, vertSrc);
  const fs = compile(gl, gl.FRAGMENT_SHADER, fragSrc);
  const program = link(gl, vs, fs);
  gl.useProgram(program);

  // Full-screen quad, two triangles, NDC + UV (UV.y flipped to match HTML image orientation).
  const verts = new Float32Array([
    -1, -1, 0, 1,
    1, -1, 1, 1,
    -1, 1, 0, 0,
    -1, 1, 0, 0,
    1, -1, 1, 1,
    1, 1, 1, 0,
  ]);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

  const aPos = gl.getAttribLocation(program, "a_position");
  const aUV = gl.getAttribLocation(program, "a_uv");
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
  gl.enableVertexAttribArray(aUV);
  gl.vertexAttribPointer(aUV, 2, gl.FLOAT, false, 16, 8);

  const uSource = gl.getUniformLocation(program, "u_source");
  const uLut = gl.getUniformLocation(program, "u_lut");
  const uMix = gl.getUniformLocation(program, "u_mix");
  gl.uniform1i(uSource, 0);
  gl.uniform1i(uLut, 1);
  gl.uniform1f(uMix, 1.0);

  // --- source 2D texture ---
  const sourceTex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, sourceTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

  // --- LUT 3D texture ---
  const lutTex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_3D, lutTex);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

  // Reusable canvas for pulling pixel bytes out of the atlas PNG.
  const scratch = document.createElement("canvas");
  const scratchCtx = nonNull(
    scratch.getContext("2d", { willReadFrequently: true }),
    "scratch.getContext(2d)",
  );

  function setSource(img: HTMLImageElement | HTMLCanvasElement) {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sourceTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
  }

  function setLut(atlas: HTMLImageElement, size: number) {
    scratch.width = atlas.naturalWidth;
    scratch.height = atlas.naturalHeight;
    // The atlas is laid out so that (row, col) of the PNG = (b*size + g, r).
    // We pull the raw RGBA bytes in their natural top-down order; that is
    // exactly the byte order gl.texImage3D wants for (width=R, height=G, depth=B).
    scratchCtx.drawImage(atlas, 0, 0);
    const data = scratchCtx.getImageData(0, 0, scratch.width, scratch.height).data;

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_3D, lutTex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage3D(
      gl.TEXTURE_3D,
      0,
      gl.RGBA8,
      size,
      size,
      size,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      data,
    );
  }

  function setMix(mix: number) {
    gl.useProgram(program);
    gl.uniform1f(uMix, mix);
  }

  function resize(w: number, h: number) {
    canvas.width = w;
    canvas.height = h;
    gl.viewport(0, 0, w, h);
  }

  function render() {
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  function dispose() {
    gl.deleteBuffer(vbo);
    gl.deleteTexture(sourceTex);
    gl.deleteTexture(lutTex);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    gl.deleteProgram(program);
  }

  return { setSource, setLut, setMix, resize, render, dispose };
}

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Image failed to load"));
    img.src = src;
  });
}
