import type { GradeResponse } from "./types";

// In development Vite proxies /api to the Python service; set VITE_API_URL when
// the UI is served from somewhere else.
const BASE = import.meta.env.VITE_API_URL ?? "/api";

export async function gradeSheets(
  key: File,
  students: File[],
  points: number,
): Promise<GradeResponse> {
  const body = new FormData();
  body.append("key", key);
  students.forEach((student) => body.append("students", student));

  const response = await fetch(`${BASE}/grade?points=${points}`, { method: "POST", body });
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    throw new Error(detail?.detail ?? `Request failed with status ${response.status}`);
  }
  return response.json();
}
