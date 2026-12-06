export const SAFE_LIMIT = 1e5;
export const SAFE_EPS = 1e-8;

export function isFiniteNum(v: number): boolean {
  return typeof v === 'number' && Number.isFinite(v);
}

export function clamp(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  if (v < min) return min;
  if (v > max) return max;
  return v;
}

export function clampMagnitude(v: number, limit = SAFE_LIMIT): number {
  if (!Number.isFinite(v)) return 0;
  if (v > limit) return limit;
  if (v < -limit) return -limit;
  return v;
}

export function safeDiv(numerator: number, denominator: number, fallback = 0): number {
  if (!Number.isFinite(numerator) || !Number.isFinite(denominator)) return fallback;
  if (Math.abs(denominator) < SAFE_EPS) {
    const sign = denominator < 0 ? -1 : 1;
    const res = numerator / (sign * SAFE_EPS);
    return Number.isFinite(res) ? clampMagnitude(res) : fallback;
  }
  const res = numerator / denominator;
  return Number.isFinite(res) ? clampMagnitude(res) : fallback;
}

export function clampVec2(
  x: number,
  y: number,
  limit = SAFE_LIMIT
): { x: number; y: number; diverged: boolean } {
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    return { x: 0, y: 0, diverged: true };
  }
  if (Math.abs(x) > limit || Math.abs(y) > limit) {
    return {
      x: clamp(x, -limit, limit),
      y: clamp(y, -limit, limit),
      diverged: true,
    };
  }
  return { x, y, diverged: false };
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function formatNum(v: number, decimals = 3): string {
  if (!Number.isFinite(v)) return '—';
  if (Math.abs(v) < 1e-9) return (0).toFixed(decimals);
  if (Math.abs(v) >= 1e5 || (Math.abs(v) > 0 && Math.abs(v) < 1e-4)) {
    return v.toExponential(2);
  }
  return v.toFixed(decimals);
}
