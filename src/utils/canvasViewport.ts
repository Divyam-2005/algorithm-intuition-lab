import { useCallback, useEffect, useRef, useState } from 'react';
import { getCanvasTheme } from './canvasTheme';

export interface Viewport2D {
  centerX: number;
  centerY: number;
  /** Pixels per world unit (CSS pixels) */
  scale: number;
}

export function worldToScreen(
  wx: number,
  wy: number,
  vp: Viewport2D,
  width: number,
  height: number
): { sx: number; sy: number } {
  return {
    sx: width * 0.5 + (wx - vp.centerX) * vp.scale,
    sy: height * 0.5 - (wy - vp.centerY) * vp.scale,
  };
}

export function screenToWorld(
  sx: number,
  sy: number,
  vp: Viewport2D,
  width: number,
  height: number
): { wx: number; wy: number } {
  return {
    wx: vp.centerX + (sx - width * 0.5) / vp.scale,
    wy: vp.centerY - (sy - height * 0.5) / vp.scale,
  };
}

export function niceGridStep(pixelsPerUnit: number, targetPx = 72): number {
  const rawStep = targetPx / Math.max(pixelsPerUnit, 1e-6);
  const exp = Math.floor(Math.log10(rawStep));
  const base = Math.pow(10, exp);
  const frac = rawStep / base;
  if (frac < 1.5) return base;
  if (frac < 3.5) return 2 * base;
  if (frac < 7.5) return 5 * base;
  return 10 * base;
}

export function formatAxisTick(val: number, step: number): string {
  if (Math.abs(val) < step * 1e-4) return '0';
  if (Math.abs(val) >= 10000 || (Math.abs(val) > 0 && Math.abs(val) < 0.001)) {
    return val.toExponential(1);
  }
  const decimals = Math.max(0, Math.min(4, -Math.floor(Math.log10(step)) + 1));
  const fixed = val.toFixed(decimals);
  return fixed.replace(/\.?0+$/, '');
}

export function drawScientificGrid(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  vp: Viewport2D,
  options?: {
    showAxes?: boolean;
    showLabels?: boolean;
    bgColor?: string;
  }
): void {
  const showAxes = options?.showAxes ?? true;
  const showLabels = options?.showLabels ?? true;
  const palette = getCanvasTheme();

  if (options?.bgColor) {
    ctx.fillStyle =
      options.bgColor.toLowerCase() === '#090d16' ? palette.bg : options.bgColor;
    ctx.fillRect(0, 0, width, height);
  }

  const majorStep = niceGridStep(vp.scale, 76);
  const minorStep = majorStep / 5;

  const minWx = vp.centerX - (width * 0.5) / vp.scale;
  const maxWx = vp.centerX + (width * 0.5) / vp.scale;
  const minWy = vp.centerY - (height * 0.5) / vp.scale;
  const maxWy = vp.centerY + (height * 0.5) / vp.scale;

  // Minor grid lines
  ctx.lineWidth = 1;
  ctx.strokeStyle = palette.gridMinor;
  ctx.beginPath();
  const startMinorX = Math.floor(minWx / minorStep) * minorStep;
  for (let x = startMinorX; x <= maxWx; x += minorStep) {
    const sx = Math.round(width * 0.5 + (x - vp.centerX) * vp.scale) + 0.5;
    ctx.moveTo(sx, 0);
    ctx.lineTo(sx, height);
  }
  const startMinorY = Math.floor(minWy / minorStep) * minorStep;
  for (let y = startMinorY; y <= maxWy; y += minorStep) {
    const sy = Math.round(height * 0.5 - (y - vp.centerY) * vp.scale) + 0.5;
    ctx.moveTo(0, sy);
    ctx.lineTo(width, sy);
  }
  ctx.stroke();

  // Major grid lines
  ctx.strokeStyle = palette.gridMajor;
  ctx.beginPath();
  const startMajorX = Math.floor(minWx / majorStep) * majorStep;
  for (let x = startMajorX; x <= maxWx; x += majorStep) {
    const sx = Math.round(width * 0.5 + (x - vp.centerX) * vp.scale) + 0.5;
    ctx.moveTo(sx, 0);
    ctx.lineTo(sx, height);
  }
  const startMajorY = Math.floor(minWy / majorStep) * majorStep;
  for (let y = startMajorY; y <= maxWy; y += minorStep * 5) {
    const sy = Math.round(height * 0.5 - (y - vp.centerY) * vp.scale) + 0.5;
    ctx.moveTo(0, sy);
    ctx.lineTo(width, sy);
  }
  ctx.stroke();

  const origin = worldToScreen(0, 0, vp, width, height);

  if (showAxes) {
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = palette.axis;
    ctx.beginPath();
    if (origin.sy >= -2 && origin.sy <= height + 2) {
      ctx.moveTo(0, origin.sy);
      ctx.lineTo(width, origin.sy);
    }
    if (origin.sx >= -2 && origin.sx <= width + 2) {
      ctx.moveTo(origin.sx, 0);
      ctx.lineTo(origin.sx, height);
    }
    ctx.stroke();
  }

  if (showLabels) {
    ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = palette.axisLabel;

    // X labels
    const labelY = Math.min(Math.max(origin.sy + 14, 14), height - 6);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    for (let x = startMajorX; x <= maxWx; x += majorStep) {
      if (Math.abs(x) < majorStep * 0.1) continue;
      const sx = width * 0.5 + (x - vp.centerX) * vp.scale;
      if (sx < 24 || sx > width - 24) continue;
      ctx.fillText(formatAxisTick(x, majorStep), sx, labelY);
    }

    // Y labels
    const labelX = Math.min(Math.max(origin.sx - 8, 36), width - 8);
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let y = startMajorY; y <= maxWy; y += majorStep) {
      if (Math.abs(y) < majorStep * 0.1) continue;
      const sy = height * 0.5 - (y - vp.centerY) * vp.scale;
      if (sy < 14 || sy > height - 14) continue;
      ctx.fillText(formatAxisTick(y, majorStep), labelX, sy);
    }
  }
}

export interface CanvasSize {
  width: number;
  height: number;
  dpr: number;
}

/**
 * Observes container size and keeps the <canvas> backing store scaled by devicePixelRatio.
 */
export function useHiDPICanvas(
  canvasRef: React.RefObject<HTMLCanvasElement | null>,
  onResize?: (size: CanvasSize) => void
): CanvasSize {
  const [size, setSize] = useState<CanvasSize>({
    width: 800,
    height: 600,
    dpr: typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 1.5) : 1,
  });

  const onResizeRef = useRef(onResize);
  onResizeRef.current = onResize;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;

    const syncSize = () => {
      const rect = parent.getBoundingClientRect();
      const width = Math.max(1, Math.floor(rect.width));
      const height = Math.max(1, Math.floor(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const targetW = Math.floor(width * dpr);
      const targetH = Math.floor(height * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const next = { width, height, dpr };
      setSize(next);
      onResizeRef.current?.(next);
    };

    syncSize();
    const ro = new ResizeObserver(syncSize);
    ro.observe(parent);
    window.addEventListener('resize', syncSize);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', syncSize);
    };
  }, [canvasRef]);

  return size;
}

/**
 * Tracks spacebar key press for space+drag panning across canvases.
 */
export function useSpacePanKey(): boolean {
  const [spaceDown, setSpaceDown] = useState(false);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        const tag = (e.target as HTMLElement | null)?.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
        setSpaceDown(true);
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') setSpaceDown(false);
    };
    const onBlur = () => setSpaceDown(false);
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onBlur);
    };
  }, []);

  return spaceDown;
}

export function useViewportPanZoom(
  defaultViewport: Viewport2D,
  minScale = 8,
  maxScale = 1200
) {
  const viewportRef = useRef<Viewport2D>({ ...defaultViewport });
  const [version, setVersion] = useState(0);

  const resetView = useCallback(() => {
    viewportRef.current = { ...defaultViewport };
    setVersion((v) => v + 1);
  }, [defaultViewport]);

  useEffect(() => {
    const onGlobalReset = () => resetView();
    window.addEventListener('ail:reset-view', onGlobalReset);
    return () => window.removeEventListener('ail:reset-view', onGlobalReset);
  }, [resetView]);

  const setViewport = useCallback((next: Viewport2D) => {
    viewportRef.current = next;
    setVersion((v) => v + 1);
  }, []);

  const zoomAt = useCallback(
    (sx: number, sy: number, width: number, height: number, factor: number) => {
      const vp = viewportRef.current;
      const before = screenToWorld(sx, sy, vp, width, height);
      const nextScale = Math.min(maxScale, Math.max(minScale, vp.scale * factor));
      const newCenterX = before.wx - (sx - width * 0.5) / nextScale;
      const newCenterY = before.wy + (sy - height * 0.5) / nextScale;
      viewportRef.current = {
        centerX: newCenterX,
        centerY: newCenterY,
        scale: nextScale,
      };
      setVersion((v) => v + 1);
    },
    [minScale, maxScale]
  );

  const panByPixels = useCallback((dx: number, dy: number) => {
    const vp = viewportRef.current;
    viewportRef.current = {
      ...vp,
      centerX: vp.centerX - dx / vp.scale,
      centerY: vp.centerY + dy / vp.scale,
    };
    setVersion((v) => v + 1);
  }, []);

  return {
    viewportRef,
    version,
    resetView,
    setViewport,
    zoomAt,
    panByPixels,
  };
}
