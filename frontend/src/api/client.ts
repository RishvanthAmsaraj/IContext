/** Where the API and the /live socket live. Same origin by default. */

const base = import.meta.env.VITE_API_BASE ?? "";

export function liveUrl(): string {
  const override = import.meta.env.VITE_LIVE_URL;
  if (override) return override;
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}${base}/live`;
}

export function apiUrl(path: string): string {
  return `${base}${path}`;
}

export interface Health {
  status: string;
  detector: string;
  pose: string;
  describer: string;
  interaction: string;
  frames: number;
}

export async function fetchHealth(): Promise<Health | null> {
  try {
    const response = await fetch(apiUrl("/health"));
    if (!response.ok) return null;
    return (await response.json()) as Health;
  } catch {
    return null;
  }
}
