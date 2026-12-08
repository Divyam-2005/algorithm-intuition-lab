import { useEffect, useRef } from 'react';
import { subscribeCanvasTheme } from '../utils/canvasTheme';

export type FpsTarget = '30' | 'auto' | '60' | '120' | '144' | 'uncapped';

export interface TelemetrySnapshot {
  fps: number;
  frameTimeMs: number;
  viewportWidth: number;
  viewportHeight: number;
  dpr: number;
}

export interface SimulationLoopOptions {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  fixedStepSec?: number;
  maxSubSteps?: number;
  onFixedStep?: (fixedDt: number, simTimeSec: number) => void;
  onRender: (frameDtSec: number, renderTimeSec: number, interpolationAlpha: number) => void;
  onTelemetry?: (stats: TelemetrySnapshot) => void;
  viewportRef?: React.RefObject<HTMLElement | null>;
}

/**
 * Adaptive High-Refresh-Rate Engine (30 FPS Eco to 240Hz+ & Uncapped)
 * - Decouples fixed-timestep simulation/physics from frame rendering.
 * - Pauses automatically on document.visibilitychange.
 * - Auto-sleeps requestAnimationFrame when paused after a short settle window,
 *   waking immediately on user interaction (pointer, wheel, keyboard, or input).
 */
export function useSimulationLoop(options: SimulationLoopOptions): {
  stepOnce: () => void;
  resetSimTime: () => void;
  wake: () => void;
} {
  const optionsRef = useRef(options);
  optionsRef.current = options;

  const simTimeRef = useRef(0);
  const renderTimeRef = useRef(0);
  const accumulatorRef = useRef(0);
  const wakeFnRef = useRef<() => void>(() => {});

  // Wake loop whenever options change (e.g., slider drag, prop update, play/pause toggle)
  useEffect(() => {
    wakeFnRef.current();
  });

  useEffect(() => {
    let rafId = 0;
    let isDisposed = false;
    let isSleeping = false;
    let lastTimestamp = performance.now();
    let lastRenderTimestamp = lastTimestamp;
    let lastTelemetryTimestamp = lastTimestamp;
    let lastActivityTimestamp = lastTimestamp;

    const frameTimes: number[] = [];
    const frameIntervals: number[] = [];
    const MAX_SAMPLES = 30;
    const IDLE_SLEEP_MS = 450;

    const wakeLoop = () => {
      if (isDisposed) return;
      lastActivityTimestamp = performance.now();
      if (isSleeping && !document.hidden) {
        isSleeping = false;
        const now = performance.now();
        lastTimestamp = now;
        lastRenderTimestamp = now;
        rafId = requestAnimationFrame(tick);
      }
    };

    wakeFnRef.current = wakeLoop;

    const handleVisibility = () => {
      if (!document.hidden) {
        const now = performance.now();
        lastTimestamp = now;
        lastRenderTimestamp = now;
        lastTelemetryTimestamp = now;
        wakeLoop();
      }
    };

    const onUserActivity = () => wakeLoop();

    document.addEventListener('visibilitychange', handleVisibility);
    window.addEventListener('pointerdown', onUserActivity, { passive: true });
    window.addEventListener('pointermove', onUserActivity, { passive: true });
    window.addEventListener('wheel', onUserActivity, { passive: true });
    window.addEventListener('keydown', onUserActivity, { passive: true });
    window.addEventListener('input', onUserActivity, { passive: true });
    const unsubTheme = subscribeCanvasTheme(() => wakeLoop());

    const tick = (now: number) => {
      if (isDisposed) return;

      if (document.hidden) {
        isSleeping = true;
        return;
      }

      const opts = optionsRef.current;

      // Auto-sleep rAF when paused & idle for IDLE_SLEEP_MS to drop CPU/GPU near 0%
      if (!opts.isPlaying && now - lastActivityTimestamp > IDLE_SLEEP_MS) {
        isSleeping = true;
        if (opts.onTelemetry) {
          const el = opts.viewportRef?.current;
          const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
          opts.onTelemetry({
            fps: 0,
            frameTimeMs: 0,
            viewportWidth: el ? Math.round(el.clientWidth) : window.innerWidth,
            viewportHeight: el ? Math.round(el.clientHeight) : window.innerHeight,
            dpr,
          });
        }
        return;
      }

      rafId = requestAnimationFrame(tick);

      const rawDtMs = now - lastTimestamp;
      lastTimestamp = now;
      const clampedDtSec = Math.min(Math.max(rawDtMs / 1000, 0), 0.05);

      const target = opts.fpsTarget;
      if (target !== 'auto' && target !== 'uncapped') {
        const capFps = Number(target);
        const minIntervalMs = 1000 / capFps;
        const elapsedSinceRender = now - lastRenderTimestamp;
        if (elapsedSinceRender < minIntervalMs - 0.75) {
          return;
        }
        lastRenderTimestamp = now - (elapsedSinceRender % minIntervalMs);
      } else {
        lastRenderTimestamp = now;
      }

      const renderStart = performance.now();
      const fixedDt = opts.fixedStepSec ?? 1 / 60;
      const maxSubSteps = opts.maxSubSteps ?? 8;

      if (opts.isPlaying && opts.onFixedStep) {
        accumulatorRef.current += clampedDtSec * opts.speed;
        let steps = 0;
        while (accumulatorRef.current >= fixedDt && steps < maxSubSteps) {
          simTimeRef.current += fixedDt;
          opts.onFixedStep(fixedDt, simTimeRef.current);
          accumulatorRef.current -= fixedDt;
          steps++;
        }
        if (steps >= maxSubSteps) {
          accumulatorRef.current = 0;
        }
      }

      if (opts.isPlaying) {
        renderTimeRef.current += clampedDtSec * opts.speed;
      }

      const alpha = fixedDt > 0 ? Math.min(1, accumulatorRef.current / fixedDt) : 0;
      opts.onRender(clampedDtSec, renderTimeRef.current, alpha);

      const renderDurationMs = performance.now() - renderStart;

      frameTimes.push(renderDurationMs);
      if (frameTimes.length > MAX_SAMPLES) frameTimes.shift();

      if (rawDtMs > 0 && rawDtMs < 500) {
        frameIntervals.push(rawDtMs);
        if (frameIntervals.length > MAX_SAMPLES) frameIntervals.shift();
      }

      if (opts.onTelemetry && now - lastTelemetryTimestamp >= 250) {
        lastTelemetryTimestamp = now;
        const avgInterval =
          frameIntervals.length > 0
            ? frameIntervals.reduce((a, b) => a + b, 0) / frameIntervals.length
            : 16.67;
        const avgRender =
          frameTimes.length > 0
            ? frameTimes.reduce((a, b) => a + b, 0) / frameTimes.length
            : renderDurationMs;

        const effectiveInterval =
          target !== 'auto' && target !== 'uncapped'
            ? Math.max(avgInterval, 1000 / Number(target))
            : avgInterval;

        const el = opts.viewportRef?.current;
        const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
        const vw = el ? Math.round(el.clientWidth) : window.innerWidth;
        const vh = el ? Math.round(el.clientHeight) : window.innerHeight;

        opts.onTelemetry({
          fps: Math.round(1000 / Math.max(effectiveInterval, 0.1)),
          frameTimeMs: Number(avgRender.toFixed(2)),
          viewportWidth: vw,
          viewportHeight: vh,
          dpr,
        });
      }
    };

    rafId = requestAnimationFrame(tick);

    return () => {
      isDisposed = true;
      cancelAnimationFrame(rafId);
      unsubTheme();
      document.removeEventListener('visibilitychange', handleVisibility);
      window.removeEventListener('pointerdown', onUserActivity);
      window.removeEventListener('pointermove', onUserActivity);
      window.removeEventListener('wheel', onUserActivity);
      window.removeEventListener('keydown', onUserActivity);
      window.removeEventListener('input', onUserActivity);
    };
  }, []);

  return {
    stepOnce: () => {
      wakeFnRef.current();
      const opts = optionsRef.current;
      const fixedDt = opts.fixedStepSec ?? 1 / 60;
      simTimeRef.current += fixedDt;
      renderTimeRef.current += fixedDt;
      opts.onFixedStep?.(fixedDt, simTimeRef.current);
      opts.onRender(fixedDt, renderTimeRef.current, 0);
    },
    resetSimTime: () => {
      simTimeRef.current = 0;
      renderTimeRef.current = 0;
      accumulatorRef.current = 0;
      wakeFnRef.current();
    },
    wake: () => wakeFnRef.current(),
  };
}
