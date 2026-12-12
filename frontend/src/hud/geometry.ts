/**
 * Mapping boxes from the frame the detector saw onto the stage the HUD draws.
 *
 * The video fills the stage with `object-fit: cover`, so the same scale and
 * centring offsets apply to a box. A mirrored video mirrors its boxes too, or
 * every tag would sit on the wrong side of the object.
 */

import type { Box, FrameGeometry } from "../api/contract";

/** The HUD's reference frame. Every HUD position is in these px. */
export const STAGE_WIDTH = 1600;
export const STAGE_HEIGHT = 900;

export function frameToStage(box: Box, frame: FrameGeometry, mirror: boolean): Box {
  const cover = Math.max(STAGE_WIDTH / frame.video_width, STAGE_HEIGHT / frame.video_height);
  const offsetX = (STAGE_WIDTH - frame.video_width * cover) / 2;
  const offsetY = (STAGE_HEIGHT - frame.video_height * cover) / 2;
  const scaleX = (frame.video_width / frame.frame_width) * cover;
  const scaleY = (frame.video_height / frame.frame_height) * cover;
  const width = box.width * scaleX;
  const x = offsetX + box.x * scaleX;
  return {
    x: mirror ? STAGE_WIDTH - x - width : x,
    y: offsetY + box.y * scaleY,
    width,
    height: box.height * scaleY,
  };
}

/** The bracketed box: the detection grown a little, so the brackets sit outside it. */
export function bracketBox(box: Box): Box {
  return {
    x: box.x - 8,
    y: box.y - 8,
    width: box.width + 16,
    height: box.height + 16,
  };
}

/** The scale and offsets that fit the stage into a viewport. */
export function fitStage(viewportWidth: number, viewportHeight: number) {
  const scale = Math.min(viewportWidth / STAGE_WIDTH, viewportHeight / STAGE_HEIGHT);
  return {
    scale,
    left: (viewportWidth - STAGE_WIDTH * scale) / 2,
    top: (viewportHeight - STAGE_HEIGHT * scale) / 2,
  };
}
