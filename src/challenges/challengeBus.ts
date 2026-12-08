import { useEffect, useState } from 'react';
import type { LabMetrics } from './types';

const COMPLETED_STORAGE_KEY = 'ail_completed_challenges_v1';
const VISITED_STORAGE_KEY = 'ail_visited_labs_v1';
const THROTTLE_MS = 250; // ~4 updates/sec max

const latestMetrics = new Map<number, LabMetrics>();
const lastEmitTime = new Map<number, number>();
const pendingTimers = new Map<number, number>();
const metricListeners = new Map<number, Set<() => void>>();

const completionListeners = new Set<() => void>();
const visitedListeners = new Set<() => void>();

function notifyMetricListeners(labId: number): void {
  const subs = metricListeners.get(labId);
  if (!subs) return;
  subs.forEach((cb) => cb());
}

/**
 * Throttled telemetry bridge (~4 Hz) so 144Hz canvas loops never trigger
 * unnecessary React re-renders.
 */
export function reportLabMetrics(labId: number, metrics: LabMetrics): void {
  latestMetrics.set(labId, metrics);

  const subs = metricListeners.get(labId);
  if (!subs || subs.size === 0) return;

  const now = performance.now();
  const prev = lastEmitTime.get(labId) ?? 0;

  if (now - prev >= THROTTLE_MS) {
    lastEmitTime.set(labId, now);
    const existingTimer = pendingTimers.get(labId);
    if (existingTimer !== undefined) {
      window.clearTimeout(existingTimer);
      pendingTimers.delete(labId);
    }
    notifyMetricListeners(labId);
  } else if (!pendingTimers.has(labId)) {
    const remaining = Math.max(16, THROTTLE_MS - (now - prev));
    const tid = window.setTimeout(() => {
      pendingTimers.delete(labId);
      lastEmitTime.set(labId, performance.now());
      notifyMetricListeners(labId);
    }, remaining);
    pendingTimers.set(labId, tid);
  }
}

export function getLatestLabMetrics(labId: number): LabMetrics {
  return latestMetrics.get(labId) ?? {};
}

export function useLabMetrics(labId: number): LabMetrics {
  const [snapshot, setSnapshot] = useState<LabMetrics>(() => latestMetrics.get(labId) ?? {});

  useEffect(() => {
    setSnapshot(latestMetrics.get(labId) ?? {});
    let subs = metricListeners.get(labId);
    if (!subs) {
      subs = new Set();
      metricListeners.set(labId, subs);
    }
    const onUpdate = () => {
      setSnapshot(latestMetrics.get(labId) ?? {});
    };
    subs.add(onUpdate);
    return () => {
      subs?.delete(onUpdate);
    };
  }, [labId]);

  return snapshot;
}

// --- Persistent Challenge Completion (localStorage) ---

function readCompletedMap(): Record<string, number> {
  if (typeof window === 'undefined') return {};
  try {
    const raw = window.localStorage.getItem(COMPLETED_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      const clean: Record<string, number> = {};
      for (const [k, v] of Object.entries(parsed)) {
        if (typeof v === 'number' && Number.isFinite(v)) clean[k] = v;
      }
      return clean;
    }
    return {};
  } catch {
    return {};
  }
}

let completedCache: Record<string, number> | null = null;

export function getCompletedChallenges(): Record<string, number> {
  if (!completedCache) completedCache = readCompletedMap();
  return completedCache;
}

export function markChallengeCompleted(challengeId: string): void {
  const cur = getCompletedChallenges();
  if (cur[challengeId] !== undefined) return;
  const next = { ...cur, [challengeId]: Date.now() };
  completedCache = next;
  try {
    window.localStorage.setItem(COMPLETED_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage quota issues
  }
  completionListeners.forEach((cb) => cb());
}

export function useCompletedChallenges(): Record<string, number> {
  const [completed, setCompleted] = useState<Record<string, number>>(getCompletedChallenges);

  useEffect(() => {
    const onChange = () => setCompleted({ ...getCompletedChallenges() });
    completionListeners.add(onChange);
    return () => {
      completionListeners.delete(onChange);
    };
  }, []);

  return completed;
}

// --- Persistent Visited Labs (localStorage) ---

function readVisitedSet(): number[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(VISITED_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.filter((n): n is number => typeof n === 'number' && n >= 1 && n <= 20);
    }
    return [];
  } catch {
    return [];
  }
}

let visitedCache: number[] | null = null;

export function getVisitedLabs(): number[] {
  if (!visitedCache) visitedCache = readVisitedSet();
  return visitedCache;
}

export function markLabVisited(labId: number): void {
  const cur = getVisitedLabs();
  if (cur.includes(labId)) return;
  const next = [...cur, labId];
  visitedCache = next;
  try {
    window.localStorage.setItem(VISITED_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage issues
  }
  visitedListeners.forEach((cb) => cb());
}

export function useVisitedLabs(): number[] {
  const [visited, setVisited] = useState<number[]>(getVisitedLabs);

  useEffect(() => {
    const onChange = () => setVisited([...getVisitedLabs()]);
    visitedListeners.add(onChange);
    return () => {
      visitedListeners.delete(onChange);
    };
  }, []);

  return visited;
}
