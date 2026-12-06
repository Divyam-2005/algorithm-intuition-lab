import { useEffect, useRef } from 'react';

export type FpsTarget = 'auto' | '60' | '120' | '144' | 'uncapped';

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
 * Adaptive High-Refresh-Rate Engine (60Hz to 240Hz+ & Custom FPS Cap)
 * Decouples fixed-timestep simulation/physics from frame rendering and pauses
 * automatically on document.visibilitychange.
 */
export function useSimulationLoop(options: SimulationLoopOptions): {
  stepOnce: () => void;
  resetSimTime: () => void;
} {
  const optionsRef = useRef(options);
  optionsRef.current = options;

  const simTimeRef = useRef(0);
  const renderTimeRef = useRef(0);
  const accumulatorRef = useRef(0);

  useEffect(() => {
    let rafId = 0;
    let isDisposed = false;
    let lastTimestamp = performance.now();
    let lastRenderTimestamp = lastTimestamp;
    let lastTelemetryTimestamp = lastTimestamp;

    // Rolling average buffers (30 frames)
    const frameTimes: number[] = [];
    const frameIntervals: number[] = [];
    const MAX_SAMPLES = 30;

    const handleVisibility = () => {
      if (!document.hidden) {
        const now = performance.now();
        lastTimestamp = now;
        lastRenderTimestamp = now;
        lastTelemetryTimestamp = now;
      }
    };

    document.addEventListener('visibilitychange', handleVisibility);

    const tick = (now: number) => {
      if (isDisposed) return;
      rafId = requestAnimationFrame(tick);

      if (document.hidden) return;

      const opts = optionsRef.current;
      const rawDtMs = now - lastTimestamp;
      lastTimestamp = now;

      // Clamp dt <= 50ms to prevent tab-switch jumps
      const clampedDtSec = Math.min(Math.max(rawDtMs / 1000, 0), 0.05);

      // FPS Target gating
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

      // Advance simulation accumulator when playing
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
          // Prevent spiral of death if overloaded
          accumulatorRef.current = 0;
        }
      }

      if (opts.isPlaying) {
        renderTimeRef.current += clampedDtSec * opts.speed;
      }

      const alpha = fixedDt > 0 ? Math.min(1, accumulatorRef.current / fixedDt) : 0;
      opts.onRender(clampedDtSec, renderTimeRef.current, alpha);

      const renderDurationMs = performance.now() - renderStart;

      // Telemetry rolling window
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

        // If gated to e.g. 60fps, interval reflects actual rendered cadence
        const effectiveInterval =
          target !== 'auto' && target !== 'uncapped'
            ? Math.max(avgInterval, 1000 / Number(target))
            : avgInterval;

        const el = opts.viewportRef?.current;
        const dpr = Math.min(window.devicePixelRatio || 1, 3);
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
      document.removeEventListener('visibilitychange', handleVisibility);
    };
  }, []);

  return {
    stepOnce: () => {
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
    },
  };
}
