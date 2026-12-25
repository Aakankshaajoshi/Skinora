const SPOTS = [[196, 330], [226, 368], [180, 384], [398, 344], [372, 386], [410, 398], [262, 190], [330, 176], [322, 470]];
const HEAD = "M300 92c96 0 150 70 150 172 0 60-14 122-48 168-28 38-66 66-102 66s-74-28-102-66c-34-46-48-108-48-168 0-102 54-172 150-172z";

/** Original illustration for the welcome page. `seen` draws the same face as the software reads it. */
export default function Face({ seen = false }) {
  const c = seen
    ? { bg: "#2b1f66", skin: "#3a2c80", shade: "#463792", hair: "#1c1348", line: "#f3c2be", lip: "#8e6bb4", spot: "#ff8f7d", top: "#4f3fa0" }
    : { bg: "#f3c2be", skin: "#b97a5b", shade: "#a76a4d", hair: "#241a4d", line: "#6d3b2b", lip: "#8d4438", spot: "#8f3b2e", top: "#fbf4f2" };
  return (
    <svg viewBox="0 0 600 600" aria-hidden="true" preserveAspectRatio="xMidYMid slice">
      <rect width="600" height="600" fill={c.bg} />
      <path d="M300 40c-138 0-200 96-196 222 3 88-26 128-38 196-10 58 6 142 6 142h456s16-84 6-142c-12-68-41-108-38-196C500 136 438 40 300 40z" fill={c.hair} />
      <path d="M236 440h128v80c40 18 98 30 130 80H106c32-50 90-62 130-80z" fill={c.shade} />
      <path d="M106 600c24-38 70-58 112-74 22 34 50 50 82 50s60-16 82-50c42 16 88 36 112 74z" fill={c.top} />
      <ellipse cx="150" cy="300" rx="20" ry="34" fill={c.shade} /><ellipse cx="450" cy="300" rx="20" ry="34" fill={c.shade} />
      <path d={HEAD} fill={c.skin} />
      <path d="M300 92c-86 0-144 58-150 150 60-14 118-54 150-108 32 54 90 94 150 108-6-92-64-150-150-150z" fill={c.hair} />
      <g fill="none" stroke={c.line} strokeWidth="7" strokeLinecap="round">
        <path d="M196 262c18-12 42-13 60-4M344 258c18-9 42-8 60 4" />
        <path d="M200 300c14 13 38 14 54 2M346 302c16 12 40 11 54-2" />
        <path d="M304 300c-2 28-14 50-16 66 0 10 20 12 28 6" />
      </g>
      <path d="M258 424c14-10 30-12 42-6 12-6 28-4 42 6-12 20-28 28-42 28s-30-8-42-28z" fill={c.lip} />
      {SPOTS.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={i % 3 ? 6 : 8} fill={c.spot} />)}
      {seen && (
        <g fill="none" stroke={c.line} strokeWidth="2.5">
          <g strokeDasharray="5 7">
            <ellipse cx="300" cy="196" rx="86" ry="34" /><ellipse cx="204" cy="358" rx="46" ry="48" /><ellipse cx="396" cy="358" rx="46" ry="48" /><ellipse cx="300" cy="470" rx="48" ry="20" /><ellipse cx="300" cy="334" rx="25" ry="50" />
          </g>
          {SPOTS.map(([x, y], i) => <rect key={i} x={x - 15} y={y - 15} width="30" height="30" rx="4" strokeWidth="3" />)}
        </g>
      )}
    </svg>
  );
}
