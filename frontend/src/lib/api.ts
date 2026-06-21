export type GradeResponse = {
  title: string;
  lut_size: number;
  graded_png_b64: string;
  lut_atlas_png_b64: string;
  source_size: [number, number];
};

const API_BASE = ""; // same-origin via Vite proxy in dev

async function postFiles<T>(
  path: string,
  source: File,
  reference: File,
  title: string,
): Promise<T> {
  const fd = new FormData();
  fd.append("source", source);
  fd.append("reference", reference);
  fd.append("title", title);

  const res = await fetch(`${API_BASE}${path}`, { method: "POST", body: fd });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    throw new Error(`${path} failed: ${res.status} ${text}`);
  }
  return res.json() as Promise<T>;
}

export async function gradeClassical(
  source: File,
  reference: File,
  title: string,
): Promise<GradeResponse> {
  return postFiles<GradeResponse>("/grade/classical", source, reference, title);
}

export async function downloadClassicalLut(
  source: File,
  reference: File,
  title: string,
): Promise<void> {
  const fd = new FormData();
  fd.append("source", source);
  fd.append("reference", reference);
  fd.append("title", title);

  const res = await fetch(`${API_BASE}/grade/classical-lut`, {
    method: "POST",
    body: fd,
  });
  if (!res.ok) {
    throw new Error(`/grade/classical-lut failed: ${res.status}`);
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${title || "lut_colour_grade"}.cube`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
