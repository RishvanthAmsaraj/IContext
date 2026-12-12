import { HudStage } from "./hud/HudStage";
import { readSettings } from "./hud/settings";

export function App() {
  const settings = readSettings(window.location.search);
  return (
    <HudStage
      boxes={settings.boxes}
      detail={settings.detail}
      mirror={settings.mirror}
      demo={settings.demo}
      style={settings.style}
    />
  );
}
