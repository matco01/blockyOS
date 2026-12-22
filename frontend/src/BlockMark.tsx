import { BLOCK_COLORS } from "./settings";

/** A project's mark: a small symmetric block pattern made from its id, so each project is recognizable at a glance. */
export default function BlockMark({ id, size = 28 }: { id: number; size?: number }) {
  // A multiplicative hash spreads neighbouring ids over different patterns. Six cells are drawn; the right column mirrors the left.
  const h = Math.imul(id + 1, 0x9e3779b1) >>> 0;
  const color = BLOCK_COLORS[id % BLOCK_COLORS.length];
  const cells: [number, number][] = [];
  for (let row = 0; row < 3; row++) {
    if ((h >>> (8 + row)) & 1) cells.push([0, row], [2, row]);
    if ((h >>> (16 + row)) & 1 || row === 1) cells.push([1, row]);
  }
  return (
    <svg className="block-mark" width={size} height={size} viewBox="0 0 28 28" aria-hidden="true">
      <rect width="28" height="28" rx="6" fill={color} opacity="0.16" />
      {cells.map(([x, y]) => <rect key={`${x}${y}`} x={5 + x * 6.25} y={5 + y * 6.25} width="5.5" height="5.5" rx="1.4" fill={color} />)}
    </svg>
  );
}
