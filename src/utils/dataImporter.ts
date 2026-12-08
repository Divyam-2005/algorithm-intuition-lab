import { clamp } from './safeMath';

export const MAX_IMPORT_ROWS = 2500;
export const MAX_MANIFOLD_ROWS = 180;
export const MAX_MANIFOLD_FEATURES = 8;

export type NormalizationMode = 'none' | 'zscore' | 'minmax';

export type DataCell = string | number | null;

export interface ParsedDataset {
  name: string;
  columns: string[];
  numericColumns: string[];
  rows: Array<Record<string, DataCell>>;
  totalRowCount: number;
  truncated: boolean;
  droppedMissingCount: number;
}

export interface Mapped2DPoint {
  x: number;
  y: number;
  label: 0 | 1;
  rawLabel: string;
}

export interface RocDataPoint {
  score: number;
  label: 0 | 1;
}

export interface ManifoldDatasetBundle {
  vectors: number[][];
  featureNames: string[];
  labels: string[];
  rawRowCount: number;
}

const MISSING_TOKENS = new Set(['', 'na', 'n/a', 'nan', 'null', 'none', 'nil', '?', 'undefined']);

function parseCell(raw: string): DataCell {
  const trimmed = raw.trim();
  if (MISSING_TOKENS.has(trimmed.toLowerCase())) {
    return null;
  }
  const num = Number(trimmed);
  if (trimmed !== '' && Number.isFinite(num)) {
    return num;
  }
  return trimmed;
}

function splitDelimitedLine(line: string, delimiter: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i]!;
    if (inQuotes) {
      if (ch === '"') {
        if (i + 1 < line.length && line[i + 1] === '"') {
          cur += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cur += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      out.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur);
  return out;
}

function detectDelimiter(sampleLine: string, fileName: string): string {
  const lower = fileName.toLowerCase();
  if (lower.endsWith('.tsv')) return '\t';
  const tabs = (sampleLine.match(/\t/g) ?? []).length;
  const commas = (sampleLine.match(/,/g) ?? []).length;
  const semis = (sampleLine.match(/;/g) ?? []).length;
  if (tabs > commas && tabs >= semis) return '\t';
  if (semis > commas && commas === 0) return ';';
  return ',';
}

function downsampleRows<T>(rows: T[], limit: number): { rows: T[]; truncated: boolean } {
  if (rows.length <= limit) return { rows, truncated: false };
  const picked: T[] = [];
  const step = rows.length / limit;
  for (let i = 0; i < limit; i++) {
    picked.push(rows[Math.min(rows.length - 1, Math.floor(i * step))]!);
  }
  return { rows: picked, truncated: true };
}

function finalizeDataset(
  name: string,
  columns: string[],
  rawRows: Array<Record<string, DataCell>>
): ParsedDataset {
  if (columns.length === 0 || rawRows.length === 0) {
    throw new Error('Dataset contains no valid rows or columns.');
  }

  const totalRowCount = rawRows.length;
  const { rows, truncated } = downsampleRows(rawRows, MAX_IMPORT_ROWS);

  const numericColumns: string[] = [];
  for (const col of columns) {
    let nonNull = 0;
    let numeric = 0;
    for (let r = 0; r < rows.length; r++) {
      const val = rows[r]![col];
      if (val !== null && val !== undefined) {
        nonNull++;
        if (typeof val === 'number' && Number.isFinite(val)) {
          numeric++;
        }
      }
    }
    if (nonNull > 0 && numeric / nonNull >= 0.6) {
      numericColumns.push(col);
    }
  }

  let droppedMissingCount = 0;
  for (const row of rows) {
    for (const col of columns) {
      if (row[col] === null || row[col] === undefined) {
        droppedMissingCount++;
        break;
      }
    }
  }

  return {
    name,
    columns,
    numericColumns,
    rows,
    totalRowCount,
    truncated,
    droppedMissingCount,
  };
}

export function parseDelimitedText(text: string, fileName = 'uploaded.csv'): ParsedDataset {
  const cleanText = text.replace(/^\uFEFF/, '');
  const rawLines = cleanText
    .split(/\r?\n/)
    .map((l) => l.trimEnd())
    .filter((l) => l.trim().length > 0);

  if (rawLines.length < 2) {
    throw new Error('CSV/TSV requires at least a header row and 1 data row.');
  }

  const delimiter = detectDelimiter(rawLines[0]!, fileName);
  const firstCells = splitDelimitedLine(rawLines[0]!, delimiter);
  const looksLikeHeader = firstCells.some((c) => {
    const t = c.trim();
    return t.length > 0 && !Number.isFinite(Number(t));
  });

  const rawHeaders = looksLikeHeader
    ? firstCells.map((h, idx) => h.trim() || `col_${idx + 1}`)
    : firstCells.map((_, idx) => `col_${idx + 1}`);

  // Ensure unique column names
  const seen = new Map<string, number>();
  const columns = rawHeaders.map((h) => {
    const cnt = seen.get(h) ?? 0;
    seen.set(h, cnt + 1);
    return cnt === 0 ? h : `${h}_${cnt + 1}`;
  });

  const startIdx = looksLikeHeader ? 1 : 0;
  const rows: Array<Record<string, DataCell>> = [];

  for (let i = startIdx; i < rawLines.length; i++) {
    const cells = splitDelimitedLine(rawLines[i]!, delimiter);
    const row: Record<string, DataCell> = {};
    for (let c = 0; c < columns.length; c++) {
      row[columns[c]!] = parseCell(cells[c] ?? '');
    }
    rows.push(row);
  }

  return finalizeDataset(fileName, columns, rows);
}

function normalizeJsonValue(v: unknown): DataCell {
  if (v === null || v === undefined) return null;
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  if (typeof v === 'boolean') return v ? 1 : 0;
  if (typeof v === 'string') return parseCell(v);
  return String(v);
}

export function parseJsonText(text: string, fileName = 'uploaded.json'): ParsedDataset {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new Error('Invalid JSON syntax.');
  }

  if (Array.isArray(parsed)) {
    if (parsed.length === 0) throw new Error('JSON array is empty.');
    if (Array.isArray(parsed[0])) {
      const width = (parsed[0] as unknown[]).length;
      const columns = Array.from({ length: width }, (_, i) => `f_${i + 1}`);
      const rows = (parsed as unknown[][]).map((arr) => {
        const row: Record<string, DataCell> = {};
        for (let i = 0; i < width; i++) row[columns[i]!] = normalizeJsonValue(arr[i]);
        return row;
      });
      return finalizeDataset(fileName, columns, rows);
    }

    if (typeof parsed[0] === 'object' && parsed[0] !== null) {
      const colSet = new Set<string>();
      for (let i = 0; i < Math.min(parsed.length, 200); i++) {
        const obj = parsed[i] as Record<string, unknown>;
        if (obj && typeof obj === 'object') {
          Object.keys(obj).forEach((k) => colSet.add(k));
        }
      }
      const columns = Array.from(colSet);
      const rows = (parsed as Array<Record<string, unknown>>).map((obj) => {
        const row: Record<string, DataCell> = {};
        for (const col of columns) {
          row[col] = normalizeJsonValue(obj?.[col]);
        }
        return row;
      });
      return finalizeDataset(fileName, columns, rows);
    }
  }

  if (parsed && typeof parsed === 'object') {
    const obj = parsed as Record<string, unknown>;
    const featRaw = obj.features ?? obj.X ?? obj.data;
    const lblRaw = obj.labels ?? obj.y ?? obj.target;
    const namesRaw = obj.featureNames ?? obj.columns;

    if (Array.isArray(featRaw) && featRaw.length > 0 && Array.isArray(featRaw[0])) {
      const width = (featRaw[0] as unknown[]).length;
      const featNames = Array.isArray(namesRaw)
        ? Array.from({ length: width }, (_, i) => String(namesRaw[i] ?? `f_${i + 1}`))
        : Array.from({ length: width }, (_, i) => `f_${i + 1}`);
      const hasLabels = Array.isArray(lblRaw) && lblRaw.length === featRaw.length;
      const columns = hasLabels ? [...featNames, 'label'] : featNames;
      const rows = (featRaw as unknown[][]).map((vec, idx) => {
        const row: Record<string, DataCell> = {};
        for (let c = 0; c < width; c++) {
          row[featNames[c]!] = normalizeJsonValue(vec[c]);
        }
        if (hasLabels) {
          row.label = normalizeJsonValue((lblRaw as unknown[])[idx]);
        }
        return row;
      });
      return finalizeDataset(fileName, columns, rows);
    }
  }

  throw new Error('JSON must be an array of objects or { features: number[][], labels?: [] }.');
}

export function parseDataText(text: string, fileName = 'dataset.csv'): ParsedDataset {
  const trimmed = text.trim();
  if (!trimmed) {
    throw new Error('Input file is empty.');
  }
  if (
    fileName.toLowerCase().endsWith('.json') ||
    trimmed.startsWith('{') ||
    trimmed.startsWith('[')
  ) {
    return parseJsonText(trimmed, fileName);
  }
  return parseDelimitedText(trimmed, fileName);
}

export function suggestColumns(ds: ParsedDataset): {
  xCol: string;
  yCol: string;
  labelCol: string;
  scoreCol: string;
  featureCols: string[];
} {
  const numCols = ds.numericColumns;
  const labelPattern = /^(label|target|class|species|y|is_fraud|fraud|outcome|segment|cluster)$/i;
  const scorePattern = /score|prob|pred|logit|risk|confidence/i;

  const nonNumLabel = ds.columns.find((c) => !numCols.includes(c));
  const namedLabel = ds.columns.find((c) => labelPattern.test(c.trim()));
  const labelCol = namedLabel ?? nonNumLabel ?? ds.columns[ds.columns.length - 1] ?? '';

  const featureCandidates = numCols.filter(
    (c) => c !== labelCol && !/^(id|index|row_id)$/i.test(c.trim())
  );
  const fallbackNums = featureCandidates.length >= 2 ? featureCandidates : numCols;

  const xCol = fallbackNums[0] ?? ds.columns[0] ?? '';
  const yCol = fallbackNums[1] ?? fallbackNums[0] ?? ds.columns[1] ?? xCol;
  const scoreCol =
    numCols.find((c) => scorePattern.test(c) && c !== labelCol) ?? xCol;

  const featureCols = fallbackNums.slice(0, MAX_MANIFOLD_FEATURES);

  return { xCol, yCol, labelCol, scoreCol, featureCols };
}

export function normalizeArray(
  vals: number[],
  mode: NormalizationMode,
  targetSpan = 2.2
): number[] {
  if (vals.length === 0 || mode === 'none') return vals.slice();

  if (mode === 'zscore') {
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const varSum = vals.reduce((acc, v) => acc + (v - mean) ** 2, 0);
    const std = Math.sqrt(varSum / Math.max(1, vals.length)) || 1;
    return vals.map((v) => clamp((v - mean) / std, -4.5, 4.5));
  }

  let min = Infinity;
  let max = -Infinity;
  for (const v of vals) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const span = max - min;
  if (span < 1e-9) return vals.map(() => 0);
  return vals.map((v) => (((v - min) / span) * 2 - 1) * targetSpan);
}

function toBinaryLabel(raw: DataCell, positiveToken: string | null): 0 | 1 {
  if (typeof raw === 'number') {
    if (raw === 1) return 1;
    if (raw === 0 || raw === -1) return 0;
    return raw > 0.5 ? 1 : 0;
  }
  const s = String(raw ?? '').trim().toLowerCase();
  if (s === '1' || s === 'true' || s === 'yes' || s === 'fraud' || s === 'positive') {
    return 1;
  }
  if (positiveToken && s === positiveToken.toLowerCase()) {
    return 1;
  }
  return 0;
}

export function extractMapped2D(
  ds: ParsedDataset,
  xCol: string,
  yCol: string,
  labelCol: string | null,
  normMode: NormalizationMode,
  targetSpan = 2.2
): Mapped2DPoint[] {
  const rawXs: number[] = [];
  const rawYs: number[] = [];
  const rawLabels: string[] = [];

  for (const row of ds.rows) {
    const vx = row[xCol];
    const vy = row[yCol];
    if (typeof vx !== 'number' || !Number.isFinite(vx)) continue;
    if (typeof vy !== 'number' || !Number.isFinite(vy)) continue;
    rawXs.push(vx);
    rawYs.push(vy);
    const lbl = labelCol ? row[labelCol] : 0;
    rawLabels.push(lbl === null || lbl === undefined ? '0' : String(lbl));
  }

  if (rawXs.length === 0) return [];

  // Determine canonical positive token if non-numeric classes are supplied
  const distinct = Array.from(new Set(rawLabels));
  const positiveToken = distinct.length >= 2 ? distinct[1]! : null;

  const xs = normalizeArray(rawXs, normMode, targetSpan);
  const ys = normalizeArray(rawYs, normMode, targetSpan);

  return xs.map((x, idx) => {
    const rawLblCell = labelCol ? ds.rows.find((_, rIdx) => rIdx === idx)?.[labelCol] ?? rawLabels[idx]! : 0;
    const lblStr = rawLabels[idx]!;
    const bin = labelCol
      ? toBinaryLabel(
          Number.isFinite(Number(lblStr)) ? Number(lblStr) : (lblStr || rawLblCell),
          positiveToken
        )
      : 0;
    return {
      x: clamp(x, -8, 8),
      y: clamp(ys[idx] ?? 0, -8, 8),
      label: bin,
      rawLabel: lblStr,
    };
  });
}

export function extractRocPairs(
  ds: ParsedDataset,
  scoreCol: string,
  labelCol: string
): RocDataPoint[] {
  const rawScores: number[] = [];
  const rawLabels: DataCell[] = [];

  for (const row of ds.rows) {
    const s = row[scoreCol];
    const l = row[labelCol];
    if (typeof s !== 'number' || !Number.isFinite(s) || l === null || l === undefined) continue;
    rawScores.push(s);
    rawLabels.push(l);
  }
  if (rawScores.length === 0) return [];

  const distinctStr = Array.from(new Set(rawLabels.map((v) => String(v).trim())));
  const posTok = distinctStr.length >= 2 ? distinctStr[1]! : null;

  return rawScores.map((score, i) => ({
    score,
    label: toBinaryLabel(rawLabels[i]!, posTok),
  }));
}

export function extractManifoldMatrix(
  ds: ParsedDataset,
  featureCols: string[],
  labelCol: string | null,
  normMode: NormalizationMode
): ManifoldDatasetBundle {
  const cols = featureCols.slice(0, MAX_MANIFOLD_FEATURES);
  if (cols.length < 2) {
    throw new Error('Select at least 2 numeric feature columns for Manifold embedding.');
  }

  const validRows: Array<{ vec: number[]; label: string }> = [];
  for (const row of ds.rows) {
    const vec: number[] = [];
    let ok = true;
    for (const c of cols) {
      const val = row[c];
      if (typeof val !== 'number' || !Number.isFinite(val)) {
        ok = false;
        break;
      }
      vec.push(val);
    }
    if (!ok) continue;
    const rawLbl = labelCol ? row[labelCol] : '0';
    validRows.push({
      vec,
      label: rawLbl === null || rawLbl === undefined ? '0' : String(rawLbl),
    });
  }

  if (validRows.length < 4) {
    throw new Error('Need at least 4 complete numeric rows for Manifold projection.');
  }

  const rawRowCount = validRows.length;
  const { rows: sampled } = downsampleRows(validRows, MAX_MANIFOLD_ROWS);

  // Column-wise normalization
  const dim = cols.length;
  const normalizedCols: number[][] = [];
  for (let d = 0; d < dim; d++) {
    const colVals = sampled.map((r) => r.vec[d]!);
    normalizedCols.push(normalizeArray(colVals, normMode, 2.0));
  }

  const vectors = sampled.map((_, i) => normalizedCols.map((col) => col[i]!));
  const labels = sampled.map((r) => r.label);

  return {
    vectors,
    featureNames: cols,
    labels,
    rawRowCount,
  };
}

function seededPrng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function seededGauss(rand: () => number): number {
  const u1 = Math.max(1e-7, rand());
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

export interface BuiltinDatasetEntry {
  id: string;
  label: string;
  subtitle: string;
  build: () => ParsedDataset;
}

export const BUILTIN_DATASETS: BuiltinDatasetEntry[] = [
  {
    id: 'iris-petals',
    label: 'Iris Petals (120 rows)',
    subtitle: '4 botanical features across setosa / versicolor / virginica',
    build: () => {
      const rand = seededPrng(4201);
      const specs = [
        { name: 'setosa', pl: 1.46, pw: 0.24, sl: 5.01, sw: 3.43, spl: 0.17, spw: 0.1 },
        { name: 'versicolor', pl: 4.26, pw: 1.33, sl: 5.94, sw: 2.77, spl: 0.45, spw: 0.2 },
        { name: 'virginica', pl: 5.55, pw: 2.03, sl: 6.59, sw: 2.97, spl: 0.52, spw: 0.26 },
      ];
      const rows: Array<Record<string, DataCell>> = [];
      for (let i = 0; i < 120; i++) {
        const sp = specs[i % 3]!;
        const pl = Number(clamp(sp.pl + seededGauss(rand) * sp.spl, 0.8, 7.1).toFixed(2));
        const pw = Number(clamp(sp.pw + seededGauss(rand) * sp.spw, 0.1, 2.7).toFixed(2));
        const sl = Number((sp.sl + (pl - sp.pl) * 0.45 + seededGauss(rand) * 0.25).toFixed(2));
        const sw = Number((sp.sw + seededGauss(rand) * 0.28).toFixed(2));
        rows.push({
          petal_length: pl,
          petal_width: pw,
          sepal_length: sl,
          sepal_width: sw,
          species: sp.name,
        });
      }
      return finalizeDataset('Iris Petals (Built-in)', [
        'petal_length',
        'petal_width',
        'sepal_length',
        'sepal_width',
        'species',
      ], rows);
    },
  },
  {
    id: 'fraud-scores',
    label: 'Imbalanced Fraud Scores (200 rows)',
    subtitle: '9% positive fraud prevalence with continuous risk scores',
    build: () => {
      const rand = seededPrng(9012);
      const rows: Array<Record<string, DataCell>> = [];
      for (let i = 0; i < 200; i++) {
        const isFraud = i % 11 === 0 ? 1 : 0;
        const score = Number(
          clamp((isFraud === 1 ? 1.35 : -0.95) + seededGauss(rand) * 0.92, -3.8, 3.8).toFixed(3)
        );
        const amountLog = Number(
          clamp((isFraud === 1 ? 5.6 : 3.4) + seededGauss(rand) * 0.9, 1.0, 8.2).toFixed(2)
        );
        const velocity = Math.max(0, Math.round((isFraud === 1 ? 7 : 2) + seededGauss(rand) * 2.1));
        rows.push({
          risk_score: score,
          tx_amount_log: amountLog,
          velocity_1h: velocity,
          actual_label: isFraud,
        });
      }
      return finalizeDataset(
        'Imbalanced Fraud Scores (Built-in)',
        ['risk_score', 'tx_amount_log', 'velocity_1h', 'actual_label'],
        rows
      );
    },
  },
  {
    id: 'customer-segments',
    label: 'Customer Segments (120 rows)',
    subtitle: '5 retail behavioral features across VIP / Regular / Dormant tiers',
    build: () => {
      const rand = seededPrng(7331);
      const tiers = [
        { seg: 'VIP', inc: 108, spend: 82, rec: 9, ten: 44, ord: 28 },
        { seg: 'Regular', inc: 62, spend: 52, rec: 28, ten: 26, ord: 13 },
        { seg: 'Dormant', inc: 38, spend: 21, rec: 96, ten: 12, ord: 3 },
      ];
      const rows: Array<Record<string, DataCell>> = [];
      for (let i = 0; i < 120; i++) {
        const t = tiers[i % 3]!;
        const inc = Number(clamp(t.inc + seededGauss(rand) * 14, 15, 160).toFixed(1));
        const spend = Number(clamp(t.spend + (inc - t.inc) * 0.25 + seededGauss(rand) * 10, 2, 100).toFixed(1));
        const rec = Math.max(1, Math.round(t.rec + seededGauss(rand) * 12));
        const ten = Math.max(1, Math.round(t.ten + seededGauss(rand) * 7));
        const ord = Math.max(1, Math.round(t.ord + seededGauss(rand) * 4));
        rows.push({
          annual_income_k: inc,
          spending_score: spend,
          recency_days: rec,
          tenure_months: ten,
          orders_per_yr: ord,
          segment: t.seg,
        });
      }
      return finalizeDataset(
        'Customer Segments (Built-in)',
        ['annual_income_k', 'spending_score', 'recency_days', 'tenure_months', 'orders_per_yr', 'segment'],
        rows
      );
    },
  },
];
