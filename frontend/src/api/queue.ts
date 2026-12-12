/** API calls for the label-later queue, sessions and facts. */

import { apiUrl } from "./client";

export interface Sighting {
  id: number;
  seen_at: number;
  label: string;
  display_name: string;
  confidence: number;
  box: { x: number; y: number; width: number; height: number };
  reclassified: boolean;
}

export interface Session {
  id: number;
  started_at: number;
  ended_at: number | null;
  frames: number;
  detector: string;
}

export interface Fact {
  id: number;
  subject: string;
  text: string;
  source: string;
  created_at: number;
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(apiUrl(path), init);
  const body = await response.json().catch(() => ({}));
  if (!response.ok || body.ok === false) {
    throw new Error(body.error ?? `request failed (${response.status})`);
  }
  return body as T;
}

export async function fetchQueue(limit = 100): Promise<Sighting[]> {
  const body = await call<{ sightings: Sighting[] }>(`/api/queue?limit=${limit}`);
  return body.sightings;
}

export async function labelSighting(id: number, name: string): Promise<void> {
  await call(`/api/queue/${id}/label`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
}

export async function discardSighting(id: number): Promise<void> {
  await call(`/api/queue/${id}`, { method: "DELETE" });
}

export async function fetchSessions(limit = 50): Promise<Session[]> {
  const body = await call<{ sessions: Session[] }>(`/api/sessions?limit=${limit}`);
  return body.sessions;
}

export async function fetchFacts(subject: string, limit = 50): Promise<Fact[]> {
  const body = await call<{ facts: Fact[] }>(
    `/api/facts/${encodeURIComponent(subject)}?limit=${limit}`,
  );
  return body.facts;
}
