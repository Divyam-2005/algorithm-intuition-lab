import React, { useEffect, useRef, useState } from 'react';
import { AlertCircle, ClipboardPaste, Check, X } from 'lucide-react';
import { clamp } from '../utils/safeMath';

export interface ParsedMatrixResult {
  rows: number[][];
}

/**
 * Safely parses NumPy `[[2, -1], [1, 3]]` or MATLAB `2 -1; 1 3` matrix strings
 * without eval/Function execution.
 */
export function parseNumericMatrix(raw: string): ParsedMatrixResult {
  const cleaned = raw.trim();
  if (!cleaned) {
    throw new Error('Paste a 2x2 matrix such as [[2, -1], [1, 3]] or 2 -1; 1 3.');
  }

  let rows: number[][] = [];

  // 1. Try JSON array syntax first (e.g., [[2, -1], [1, 3]])
  if (cleaned.startsWith('[')) {
    try {
      const jsonNormalized = cleaned.replace(/;/g, '],[');
      const candidate = jsonNormalized.includes('],[') && !jsonNormalized.startsWith('[[')
        ? `[${jsonNormalized}]`
        : jsonNormalized;
      const parsed: unknown = JSON.parse(candidate);
      if (Array.isArray(parsed) && parsed.length > 0 && Array.isArray(parsed[0])) {
        rows = (parsed as unknown[][]).map((r) =>
          r.map((cell) => {
            const v = Number(cell);
            if (!Number.isFinite(v)) throw new Error('Non-numeric matrix entry detected.');
            return v;
          })
        );
      }
    } catch {
      // Fall through to MATLAB / row-wise parser
    }
  }

  // 2. MATLAB / CSV / space-separated lines parser
  if (rows.length === 0) {
    const stripped = cleaned.replace(/^\[+/, '').replace(/\]+$/, '').trim();
    const rowTokens = stripped.includes(';')
      ? stripped.split(';')
      : stripped.split(/\r?\n/);

    rows = rowTokens
      .map((line) => line.replace(/[\[\]]/g, '').trim())
      .filter((line) => line.length > 0)
      .map((line) => {
        const parts = line
          .split(/[\s,\t]+/)
          .map((p) => p.trim())
          .filter((p) => p.length > 0);
        return parts.map((p) => {
          const v = Number(p);
          if (!Number.isFinite(v)) {
            throw new Error(`Invalid numeric entry "${p}".`);
          }
          return v;
        });
      });
  }

  if (rows.length < 2) {
    throw new Error('Matrix must have at least 2 rows.');
  }
  const width = rows[0]!.length;
  if (width < 2 || rows.some((r) => r.length !== width)) {
    throw new Error('All matrix rows must have the same number of columns (>= 2).');
  }
  if (rows.length > 2500) {
    rows = rows.slice(0, 2500);
  }

  return { rows };
}

interface MatrixPastePopoverProps {
  mode: '2x2' | 'pca';
  onApply2x2?: (mat: [number, number, number, number]) => void;
  onApplyPoints?: (pts: Array<{ x: number; y: number }>, label: string) => void;
}

export const MatrixPastePopover: React.FC<MatrixPastePopoverProps> = ({
  mode,
  onApply2x2,
  onApplyPoints,
}) => {
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState(
    mode === '2x2' ? '[[2, -1], [1, 3]]' : '[[2.4, 1.5], [1.5, 1.3]]'
  );
  const [error, setError] = useState<string | null>(null);
  const [appliedFlash, setAppliedFlash] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const handleApply = () => {
    setError(null);
    try {
      const { rows } = parseNumericMatrix(input);

      if (mode === '2x2') {
        if (rows.length !== 2 || rows[0]!.length !== 2) {
          setError('Expected a 2x2 matrix (e.g. [[2, -1], [1, 3]] or 2 -1; 1 3).');
          return;
        }
        const mat: [number, number, number, number] = [
          clamp(rows[0]![0]!, -6, 6),
          clamp(rows[0]![1]!, -6, 6),
          clamp(rows[1]![0]!, -6, 6),
          clamp(rows[1]![1]!, -6, 6),
        ];
        onApply2x2?.(mat);
      } else {
        // PCA mode supports BOTH a 2x2 Covariance Matrix OR an N x 2 data point matrix
        if (rows.length === 2 && rows[0]!.length === 2) {
          const sxx = Math.max(0.05, Math.abs(rows[0]![0]!));
          const syy = Math.max(0.05, Math.abs(rows[1]![1]!));
          const sxyRaw = 0.5 * (rows[0]![1]! + rows[1]![0]!);
          const maxOff = Math.sqrt(sxx * syy) * 0.96;
          const sxy = clamp(sxyRaw, -maxOff, maxOff);

          // Exact 2x2 symmetric eigendecomposition to synthesize points matching covariance Σ
          const tr = sxx + syy;
          const det = sxx * syy - sxy * sxy;
          const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
          const l1 = Math.max(0.02, (tr + disc) * 0.5);
          const l2 = Math.max(0.02, (tr - disc) * 0.5);
          const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy);
          const ct = Math.cos(theta);
          const st = Math.sin(theta);
          const s1 = Math.sqrt(l1);
          const s2 = Math.sqrt(l2);

          const pts: Array<{ x: number; y: number }> = [];
          for (let i = 0; i < 64; i++) {
            const u1 = Math.max(1e-7, Math.random());
            const u2 = Math.random();
            const z0 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * s1;
            const z1 = Math.sqrt(-2 * Math.log(u1)) * Math.sin(2 * Math.PI * u2) * s2;
            pts.push({
              x: clamp(z0 * ct - z1 * st, -8, 8),
              y: clamp(z0 * st + z1 * ct, -8, 8),
            });
          }
          onApplyPoints?.(pts, `Cov [[${sxx.toFixed(1)},${sxy.toFixed(1)}],[${sxy.toFixed(1)},${syy.toFixed(1)}]]`);
        } else if (rows[0]!.length === 2) {
          const pts = rows.map((r) => ({
            x: clamp(r[0]!, -12, 12),
            y: clamp(r[1]!, -12, 12),
          }));
          onApplyPoints?.(pts, `Pasted (${pts.length} pts)`);
        } else {
          setError('Paste either a 2x2 covariance matrix or an N×2 coordinate matrix.');
          return;
        }
      }

      setAppliedFlash(true);
      window.setTimeout(() => setAppliedFlash(false), 1400);
      setOpen(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to parse matrix.');
    }
  };

  return (
    <div ref={rootRef} className="relative inline-block">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium border transition-colors ${
          appliedFlash
            ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
            : 'bg-[#0D1320] hover:bg-[#192338] text-cyan-300 border-[#263246]'
        }`}
        title="Paste NumPy or MATLAB matrix"
      >
        {appliedFlash ? (
          <Check className="w-3 h-3 text-emerald-400" />
        ) : (
          <ClipboardPaste className="w-3 h-3" />
        )}
        <span>{appliedFlash ? 'Applied' : 'Paste Matrix'}</span>
      </button>

      {open && (
        <div className="fixed sm:absolute left-4 sm:left-auto sm:right-0 mt-2 w-72 rounded-xl bg-[#111827] border border-[#263246] shadow-2xl p-3 z-50 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold text-slate-200">
              {mode === '2x2' ? 'Paste 2×2 Matrix (NumPy / MATLAB)' : 'Paste 2×2 Covariance or N×2 Points'}
            </span>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="p-0.5 text-slate-400 hover:text-slate-100"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>

          <textarea
            rows={3}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={mode === '2x2' ? '[[2, -1], [1, 3]]  or  2 -1; 1 3' : '[[2.4, 1.5], [1.5, 1.3]]  or  2.4 1.5; 1.5 1.3'}
            className="w-full px-2.5 py-1.5 rounded-lg bg-[#090D16] border border-[#263246] focus:border-cyan-500 focus:outline-none font-mono text-xs text-slate-100"
          />

          <div className="text-[10px] text-slate-400">
            Supports <code className="text-cyan-300">[[a, b], [c, d]]</code> and{' '}
            <code className="text-cyan-300">a b; c d</code>
          </div>

          {error && (
            <div className="flex items-start gap-1.5 px-2 py-1.5 rounded-lg bg-rose-500/15 border border-rose-500/40 text-[11px] text-rose-200">
              <AlertCircle className="w-3.5 h-3.5 shrink-0 text-rose-400 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          <div className="flex justify-end gap-1.5">
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="px-2.5 py-1 rounded-md bg-[#090D16] border border-[#1F2937] text-[11px] text-slate-300"
            >
              Cancel
            </button>
            <button
              type="button"
              onClick={handleApply}
              className="px-3 py-1 rounded-md bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-500/45 text-[11px] font-semibold text-cyan-200"
            >
              Apply Matrix
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
