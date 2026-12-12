/** A drawn room, standing in for the camera feed in demo mode. */
export function DemoScene() {
  return (
    <svg
      viewBox="0 0 1600 900"
      width="1600"
      height="900"
      aria-hidden="true"
      style={{ position: "absolute", inset: 0 }}
    >
      <defs>
        <linearGradient id="wall" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#3a4150" />
          <stop offset="1" stopColor="#2a2f3a" />
        </linearGradient>
        <linearGradient id="floor" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#5a4a3f" />
          <stop offset="1" stopColor="#3d322a" />
        </linearGradient>
        <radialGradient id="glow" cx="0.82" cy="0.3" r="0.5">
          <stop offset="0" stopColor="#ffd9a0" stopOpacity="0.35" />
          <stop offset="1" stopColor="#ffd9a0" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width="1600" height="620" fill="url(#wall)" />
      <rect y="620" width="1600" height="280" fill="url(#floor)" />
      <rect width="1600" height="900" fill="url(#glow)" />

      {/* window */}
      <rect x="90" y="90" width="330" height="380" rx="8" fill="#8fb4d6" />
      <rect x="90" y="90" width="330" height="380" rx="8" fill="none" stroke="#1d2028" strokeWidth="10" />
      <line x1="255" y1="90" x2="255" y2="470" stroke="#1d2028" strokeWidth="8" />

      {/* desk */}
      <rect x="120" y="700" width="980" height="26" rx="6" fill="#6b5646" />
      <rect x="160" y="726" width="22" height="150" fill="#55463a" />
      <rect x="1040" y="726" width="22" height="150" fill="#55463a" />

      {/* laptop */}
      <rect x="190" y="520" width="300" height="190" rx="10" fill="#20242c" />
      <rect x="204" y="534" width="272" height="162" rx="6" fill="#3b6ea8" />

      {/* person */}
      <ellipse cx="670" cy="330" rx="86" ry="104" fill="#c68b66" />
      <path d="M584 330 C584 230 756 230 756 330 C756 280 584 280 584 330 Z" fill="#2a2320" />
      <path d="M520 700 C520 500 820 500 820 700 Z" fill="#6f8f6a" />
      <rect x="742" y="340" width="86" height="132" rx="12" fill="#16181d" />

      {/* cup */}
      <rect x="1010" y="590" width="90" height="110" rx="12" fill="#e8e4dc" />
    </svg>
  );
}
