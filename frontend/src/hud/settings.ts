/** HUD settings from the URL, so a display can be tuned without a rebuild. */

import type { CSSProperties } from "react";

/** CSSProperties has no index signature for custom properties, so name them. */
type TokenStyle = CSSProperties & {
  "--hud-tag-bg"?: string;
  "--hud-glass-bg"?: string;
  "--hud-accent"?: string;
};

const ACCENTS: Record<string, string> = {
  yellow: "#ffd84d",
  cyan: "#7fdbff",
  green: "#9ef0b4",
  white: "#ffffff",
};

function clamp(value: number, low: number, high: number): number {
  return Math.min(high, Math.max(low, value));
}

function off(value: string | null): boolean {
  return value !== null && ["0", "false", "off", "no"].includes(value.toLowerCase());
}

export interface HudSettings {
  boxes: boolean;
  detail: boolean;
  mirror: boolean;
  /** Draw a fixed scene instead of opening the camera. */
  demo: boolean;
  /** Spread onto the stage, so an override reaches every descendant as a variable. */
  style: TokenStyle;
}

export function readSettings(search: string): HudSettings {
  const params = new URLSearchParams(search);
  const style: TokenStyle = {};

  const tag = params.get("tag");
  if (tag !== null && !Number.isNaN(Number(tag))) {
    const alpha = clamp(Number(tag), 0.2, 0.85);
    style["--hud-tag-bg"] = `rgba(0, 0, 0, ${alpha})`;
  }

  const glass = params.get("glass");
  if (glass !== null && !Number.isNaN(Number(glass))) {
    const alpha = clamp(Number(glass), 0.1, 0.85);
    style["--hud-glass-bg"] = `rgba(18, 20, 26, ${alpha})`;
  }

  const accent = params.get("accent");
  if (accent !== null) {
    const named = ACCENTS[accent.toLowerCase()];
    const hex = /^#?[0-9a-f]{3}([0-9a-f]{3})?$/i.test(accent) ? `#${accent.replace("#", "")}` : null;
    const chosen = named ?? hex;
    if (chosen) style["--hud-accent"] = chosen;
  }

  return {
    boxes: !off(params.get("boxes")),
    detail: !off(params.get("detail")),
    mirror: params.get("mirror") === "1",
    demo: params.get("demo") === "1",
    style,
  };
}
