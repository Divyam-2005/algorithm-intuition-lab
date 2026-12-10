import type React from 'react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { getCanvasTheme } from '../utils/canvasTheme';

export const TOUCH_HIT_RADIUS = 28;

export interface Viewport2D {
  centerX: number;
  centerY: number;
  /** Pixels per world unit (CSS pixels) */
  scale: number;
}

export interface CanvasSize {
  width: number;
  height: number;
  dpr: number;
}

export interface TouchGestureHandlers {
  /** Return true if a draggable handle / paint gesture claimed this touch (suppresses pan). */
  onStart?: (sx: number, sy: number, hitRadius: number) => boolean;
  onMove?: (sx: number, sy: number) => void;
  onEnd?: () => void;
  onCancel?: () => void;
}

export interface CanvasTouchBindings {
  onTouchStart: (e: React.TouchEvent<HTMLCanvasElement>) => void;
  onTouchMove: (e: React.TouchEvent<HTMLCanvasElement>) => void;
  onTouchEnd: (e: React.TouchEvent<HTMLCanvasElement>) => void;
  onTouchCancel: (e: React.TouchEvent<HTMLCanvasElement>) => void;
}

export function getHitRadius(isTouch: boolean, desktopRadius = 16): number {
  return isTouch ? Math.max(TOUCH_HIT_RADIUS, desktopRadius) : desktopRadius;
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

  ctx.save();
  try {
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
  } finally {
    ctx.restore();
  }
}

/**
 * Observes container size, enforces touch-action: none, and keeps <canvas> scaled by DPR <= 1.5.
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
    canvas.style.touchAction = 'none';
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

  const touchStateRef = useRef<{
    mode: 'none' | 'handle' | 'pan' | 'pinch';
    lastX: number;
    lastY: number;
    pinchDist: number;
    pinchMidX: number;
    pinchMidY: number;
  }>({
    mode: 'none',
    lastX: 0,
    lastY: 0,
    pinchDist: 0,
    pinchMidX: 0,
    pinchMidY: 0,
  });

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

  /**
   * Binds single-finger pan (or interactive handle drag with >= 24px touch hit radius)
   * and two-finger pinch-to-zoom around midpoint.
   */
  const bindTouchGestures = useCallback(
    (size: Pick<CanvasSize, 'width' | 'height'>, handlers?: TouchGestureHandlers): CanvasTouchBindings => {
      const toLocal = (touch: React.Touch, rect: DOMRect) => ({
        sx: touch.clientX - rect.left,
        sy: touch.clientY - rect.top,
      });

      return {
        onTouchStart: (e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const st = touchStateRef.current;

          if (e.touches.length === 1) {
            const { sx, sy } = toLocal(e.touches[0]!, rect);
            st.lastX = sx;
            st.lastY = sy;
            if (handlers?.onStart && handlers.onStart(sx, sy, TOUCH_HIT_RADIUS)) {
              st.mode = 'handle';
            } else {
              st.mode = 'pan';
            }
          } else if (e.touches.length >= 2) {
            if (st.mode === 'handle') {
              handlers?.onCancel?.();
            }
            const p1 = toLocal(e.touches[0]!, rect);
            const p2 = toLocal(e.touches[1]!, rect);
            st.mode = 'pinch';
            st.pinchDist = Math.max(1, Math.hypot(p2.sx - p1.sx, p2.sy - p1.sy));
            st.pinchMidX = (p1.sx + p2.sx) * 0.5;
            st.pinchMidY = (p1.sy + p2.sy) * 0.5;
          }
        },
        onTouchMove: (e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const st = touchStateRef.current;

          if (e.touches.length >= 2) {
            const p1 = toLocal(e.touches[0]!, rect);
            const p2 = toLocal(e.touches[1]!, rect);
            const dist = Math.max(1, Math.hypot(p2.sx - p1.sx, p2.sy - p1.sy));
            const midX = (p1.sx + p2.sx) * 0.5;
            const midY = (p1.sy + p2.sy) * 0.5;

            if (st.mode !== 'pinch') {
              if (st.mode === 'handle') handlers?.onCancel?.();
              st.mode = 'pinch';
              st.pinchDist = dist;
              st.pinchMidX = midX;
              st.pinchMidY = midY;
              return;
            }

            const dx = midX - st.pinchMidX;
            const dy = midY - st.pinchMidY;
            if (Math.abs(dx) > 0.01 || Math.abs(dy) > 0.01) {
              panByPixels(dx, dy);
            }
            const factor = dist / Math.max(1, st.pinchDist);
            if (Math.abs(factor - 1) > 0.002) {
              zoomAt(midX, midY, size.width, size.height, factor);
            }
            st.pinchDist = dist;
            st.pinchMidX = midX;
            st.pinchMidY = midY;
            return;
          }

          if (e.touches.length === 1) {
            const { sx, sy } = toLocal(e.touches[0]!, rect);
            if (st.mode === 'handle') {
              handlers?.onMove?.(sx, sy);
            } else if (st.mode === 'pan') {
              panByPixels(sx - st.lastX, sy - st.lastY);
            }
            st.lastX = sx;
            st.lastY = sy;
          }
        },
        onTouchEnd: (e) => {
          const st = touchStateRef.current;
          if (e.touches.length === 0) {
            if (st.mode === 'handle') {
              handlers?.onEnd?.();
            }
            st.mode = 'none';
          } else if (e.touches.length === 1) {
            const rect = e.currentTarget.getBoundingClientRect();
            const { sx, sy } = toLocal(e.touches[0]!, rect);
            st.mode = 'pan';
            st.lastX = sx;
            st.lastY = sy;
          }
        },
        onTouchCancel: () => {
          const st = touchStateRef.current;
          if (st.mode === 'handle') {
            handlers?.onCancel?.();
          }
          st.mode = 'none';
        },
      };
    },
    [panByPixels, zoomAt]
  );

  return {
    viewportRef,
    version,
    resetView,
    setViewport,
    zoomAt,
    panByPixels,
    bindTouchGestures,
  };
}

export const useCanvasViewport = useViewportPanZoom;
