export type ThemeMode = 'dark' | 'light';

export interface CanvasThemePalette {
  mode: ThemeMode;
  isLight: boolean;
  bg: string;
  surface: string;
  surfaceAlt: string;
  panelOverlay: string;
  panelBorder: string;
  gridMinor: string;
  gridMajor: string;
  axis: string;
  axisLabel: string;
  textPrimary: string;
  textSecondary: string;
  textMuted: string;
  pointStroke: string;
  boundaryStroke: string;
  curvePrimary: string;
  curveSecondary: string;
  curveTertiary: string;
  curveQuaternary: string;
  curveAccent: string;
  series: [string, string, string, string, string, string];
  clusterRgb: Array<[number, number, number]>;
  badgeBg: string;
  badgeBorder: string;
  badgeText: string;
  badgeAccent: string;
}

const DARK_PALETTE: CanvasThemePalette = {
  mode: 'dark',
  isLight: false,
  bg: '#090D16',
  surface: '#111827',
  surfaceAlt: '#0D1320',
  panelOverlay: 'rgba(17, 24, 39, 0.88)',
  panelBorder: '#1F2937',
  gridMinor: 'rgba(148, 163, 184, 0.05)',
  gridMajor: 'rgba(148, 163, 184, 0.13)',
  axis: 'rgba(148, 163, 184, 0.42)',
  axisLabel: 'rgba(148, 163, 184, 0.72)',
  textPrimary: '#F1F5F9',
  textSecondary: '#CBD5E1',
  textMuted: '#94A3B8',
  pointStroke: '#090D16',
  boundaryStroke: 'rgba(248, 250, 252, 0.88)',
  curvePrimary: '#22d3ee',
  curveSecondary: '#34d399',
  curveTertiary: '#f59e0b',
  curveQuaternary: '#a78bfa',
  curveAccent: '#fb7185',
  series: ['#22d3ee', '#34d399', '#f59e0b', '#a78bfa', '#fb7185', '#e2e8f0'],
  clusterRgb: [
    [34, 211, 238],
    [52, 211, 153],
    [251, 191, 36],
    [167, 139, 250],
    [251, 113, 133],
    [56, 189, 248],
    [244, 114, 182],
  ],
  badgeBg: 'rgba(17, 24, 39, 0.92)',
  badgeBorder: 'rgba(56, 189, 248, 0.45)',
  badgeText: '#F1F5F9',
  badgeAccent: '#22D3EE',
};

const LIGHT_PALETTE: CanvasThemePalette = {
  mode: 'light',
  isLight: true,
  bg: '#FAFAFA',
  surface: '#FFFFFF',
  surfaceAlt: '#F1F5F9',
  panelOverlay: 'rgba(255, 255, 255, 0.94)',
  panelBorder: '#CBD5E1',
  gridMinor: 'rgba(203, 213, 225, 0.55)',
  gridMajor: '#E2E8F0',
  axis: '#0F172A',
  axisLabel: '#0F172A',
  textPrimary: '#0F172A',
  textSecondary: '#334155',
  textMuted: '#475569',
  pointStroke: '#FFFFFF',
  boundaryStroke: 'rgba(15, 23, 42, 0.9)',
  curvePrimary: '#0284c7',
  curveSecondary: '#059669',
  curveTertiary: '#d97706',
  curveQuaternary: '#7c3aed',
  curveAccent: '#dc2626',
  series: ['#0284c7', '#059669', '#d97706', '#7c3aed', '#dc2626', '#0f172a'],
  clusterRgb: [
    [2, 132, 199],
    [5, 150, 105],
    [217, 119, 6],
    [124, 58, 237],
    [220, 38, 38],
    [15, 23, 42],
    [190, 24, 93],
  ],
  badgeBg: 'rgba(255, 255, 255, 0.94)',
  badgeBorder: '#CBD5E1',
  badgeText: '#0F172A',
  badgeAccent: '#0284C7',
};

let activeTheme: ThemeMode = 'dark';
const themeListeners = new Set<(mode: ThemeMode) => void>();

export function getActiveTheme(): ThemeMode {
  return activeTheme;
}

export function setActiveTheme(mode: ThemeMode): void {
  if (activeTheme === mode) return;
  activeTheme = mode;
  for (const fn of themeListeners) {
    try {
      fn(mode);
    } catch {
      // Ignore subscriber errors
    }
  }
}

export function subscribeCanvasTheme(listener: (mode: ThemeMode) => void): () => void {
  themeListeners.add(listener);
  return () => {
    themeListeners.delete(listener);
  };
}

export function getCanvasTheme(modeOverride?: ThemeMode): CanvasThemePalette {
  const mode = modeOverride ?? activeTheme;
  return mode === 'light' ? LIGHT_PALETTE : DARK_PALETTE;
}
