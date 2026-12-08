import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  Database,
  FileSpreadsheet,
  RotateCcw,
  Sparkles,
  Upload,
  X,
} from 'lucide-react';
import {
  BUILTIN_DATASETS,
  MAX_IMPORT_ROWS,
  MAX_MANIFOLD_FEATURES,
  extractManifoldMatrix,
  extractMapped2D,
  extractRocPairs,
  parseDataText,
  suggestColumns,
  type ManifoldDatasetBundle,
  type Mapped2DPoint,
  type NormalizationMode,
  type ParsedDataset,
  type RocDataPoint,
} from '../utils/dataImporter';

export type ImportSchemaKind = 'xy_label' | 'xy' | 'target_xy' | 'roc' | 'manifold';

export interface DataImportApplyPayload {
  datasetName: string;
  normalization: NormalizationMode;
  points2D?: Mapped2DPoint[];
  rocPoints?: RocDataPoint[];
  manifold?: ManifoldDatasetBundle;
}

interface DataImportModalProps {
  open: boolean;
  onClose: () => void;
  labTitle: string;
  schema: ImportSchemaKind;
  initialDataset?: ParsedDataset | null;
  hasActiveImport: boolean;
  onRestoreSynthetic: () => void;
  onApply: (payload: DataImportApplyPayload) => void;
}

export const DATA_DROP_EVENT = 'ail:external-data-drop';

let pendingDroppedDataset: ParsedDataset | null = null;
export function setPendingDroppedDataset(ds: ParsedDataset | null): void {
  pendingDroppedDataset = ds;
}
export function consumePendingDroppedDataset(): ParsedDataset | null {
  const ds = pendingDroppedDataset;
  pendingDroppedDataset = null;
  return ds;
}

export function useLabImportModalState() {
  const [importOpen, setImportOpen] = useState(false);
  const [droppedDataset, setDroppedDataset] = useState<ParsedDataset | null>(null);
  const [activeImportName, setActiveImportName] = useState<string | null>(null);
  const [importedCount, setImportedCount] = useState(0);

  useEffect(() => {
    const pending = consumePendingDroppedDataset();
    if (pending) {
      setDroppedDataset(pending);
      setImportOpen(true);
    }
    const onDropEvent = (e: Event) => {
      const ds = (e as CustomEvent<ParsedDataset>).detail;
      if (ds) {
        setDroppedDataset(ds);
        setImportOpen(true);
      }
    };
    window.addEventListener(DATA_DROP_EVENT, onDropEvent);
    return () => window.removeEventListener('ail:external-data-drop', onDropEvent);
  }, []);

  return {
    importOpen,
    setImportOpen,
    droppedDataset,
    activeImportName,
    setActiveImportName,
    importedCount,
    setImportedCount,
  };
}

export const SidebarDataImportBar: React.FC<{
  activeImportName: string | null;
  rowCount?: number;
  onOpenImport: () => void;
  onRestoreSynthetic: () => void;
}> = ({ activeImportName, rowCount, onOpenImport, onRestoreSynthetic }) => {
  return (
    <div className="p-3.5 border-b border-[#1F2937] space-y-2">
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={onOpenImport}
          className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 border border-cyan-500/40 text-xs font-medium transition-colors"
        >
          <Upload className="w-3.5 h-3.5" />
          <span>Import CSV / JSON</span>
        </button>

        {activeImportName && (
          <button
            type="button"
            onClick={onRestoreSynthetic}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#0D1320] hover:bg-[#192338] border border-[#263246] text-[11px] text-slate-300 transition-colors"
            title="Restore default synthetic dataset"
          >
            <RotateCcw className="w-3 h-3 text-amber-400" />
            <span>Restore</span>
          </button>
        )}
      </div>

      {activeImportName && (
        <div className="flex items-center justify-between gap-2 px-2.5 py-1 rounded-md bg-emerald-500/10 border border-emerald-500/30 text-[11px] text-emerald-300">
          <span className="truncate font-medium">BYOD: {activeImportName}</span>
          {rowCount !== undefined && (
            <span className="font-mono shrink-0">{rowCount} rows</span>
          )}
        </div>
      )}
    </div>
  );
};

export const DataImportModal: React.FC<DataImportModalProps> = ({
  open,
  onClose,
  labTitle,
  schema,
  initialDataset,
  hasActiveImport,
  onRestoreSynthetic,
  onApply,
}) => {
  const [dataset, setDataset] = useState<ParsedDataset | null>(initialDataset ?? null);
  const [error, setError] = useState<string | null>(null);
  const [draggingOver, setDraggingOver] = useState(false);
  const [pasteMode, setPasteMode] = useState(false);
  const [rawText, setRawText] = useState('');

  const [xCol, setXCol] = useState('');
  const [yCol, setYCol] = useState('');
  const [labelCol, setLabelCol] = useState('');
  const [scoreCol, setScoreCol] = useState('');
  const [featureCols, setFeatureCols] = useState<string[]>([]);
  const [normMode, setNormMode] = useState<NormalizationMode>(
    schema === 'roc' ? 'none' : 'zscore'
  );

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const applyParsedDataset = useCallback((ds: ParsedDataset) => {
    setDataset(ds);
    setError(null);
    const s = suggestColumns(ds);
    setXCol(s.xCol);
    setYCol(s.yCol);
    setLabelCol(s.labelCol);
    setScoreCol(s.scoreCol);
    setFeatureCols(s.featureCols);
  }, []);

  useEffect(() => {
    if (initialDataset) {
      applyParsedDataset(initialDataset);
    }
  }, [initialDataset, applyParsedDataset]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  const handleFile = async (file: File) => {
    if (file.size > 6 * 1024 * 1024) {
      setError('File exceeds 6 MB client-side safety limit.');
      return;
    }
    try {
      const text = await file.text();
      const parsed = parseDataText(text, file.name);
      applyParsedDataset(parsed);
      setPasteMode(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to parse file.');
    }
  };

  const handleLoadBuiltin = (id: string) => {
    const entry = BUILTIN_DATASETS.find((b) => b.id === id);
    if (!entry) return;
    try {
      applyParsedDataset(entry.build());
      setPasteMode(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed loading built-in dataset.');
    }
  };

  const previewColumns = useMemo(() => dataset?.columns.slice(0, 6) ?? [], [dataset]);
  const previewRows = useMemo(() => dataset?.rows.slice(0, 4) ?? [], [dataset]);

  const toggleManifoldFeature = (col: string) => {
    setFeatureCols((prev) => {
      if (prev.includes(col)) {
        return prev.length > 2 ? prev.filter((c) => c !== col) : prev;
      }
      if (prev.length >= MAX_MANIFOLD_FEATURES) return prev;
      return [...prev, col];
    });
  };

  const handleApplyToCanvas = () => {
    if (!dataset) return;
    setError(null);
    try {
      if (schema === 'roc') {
        const rocPoints = extractRocPairs(dataset, scoreCol, labelCol);
        if (rocPoints.length < 4) {
          setError('Need at least 4 valid numeric score + binary label rows.');
          return;
        }
        onApply({
          datasetName: dataset.name,
          normalization: 'none',
          rocPoints,
        });
        onClose();
        return;
      }

      if (schema === 'manifold') {
        const manifold = extractManifoldMatrix(
          dataset,
          featureCols,
          labelCol || null,
          normMode
        );
        onApply({
          datasetName: dataset.name,
          normalization: normMode,
          manifold,
        });
        onClose();
        return;
      }

      const targetSpan = schema === 'target_xy' ? 1.85 : 2.3;
      const points2D = extractMapped2D(
        dataset,
        xCol,
        yCol,
        schema === 'xy_label' ? labelCol : null,
        normMode,
        targetSpan
      );
      if (points2D.length < 3) {
        setError('Need at least 3 valid complete numeric rows for the mapped columns.');
        return;
      }
      onApply({
        datasetName: dataset.name,
        normalization: normMode,
        points2D,
      });
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Column mapping failed.');
    }
  };

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-3 sm:p-6"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-2xl max-h-[90vh] flex flex-col rounded-2xl bg-[#0B101B] border border-[#243044] shadow-2xl overflow-hidden">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-[#1E293B] bg-[#0F1623] flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-xl bg-cyan-500/15 border border-cyan-500/40 flex items-center justify-center text-cyan-300">
              <FileSpreadsheet className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Bring Your Own Data (CSV / TSV / JSON)
              </h2>
              <p className="text-[11px] text-slate-400">
                Target Lab: {labTitle} &bull; 100% client-side, capped at {MAX_IMPORT_ROWS} rows
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-[#182234] transition-colors"
            aria-label="Close Import Modal"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 min-h-0 overflow-y-auto p-5 space-y-4">
          {/* Drag-and-drop File Zone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDraggingOver(true);
            }}
            onDragLeave={() => setDraggingOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDraggingOver(false);
              const f = e.dataTransfer.files?.[0];
              if (f) void handleFile(f);
            }}
            className={`rounded-xl border-2 border-dashed p-4 text-center transition-colors ${
              draggingOver
                ? 'border-cyan-400 bg-cyan-500/10'
                : 'border-[#263246] bg-[#0F1623] hover:border-cyan-500/50'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,.tsv,.json,text/csv,text/tab-separated-values,application/json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleFile(f);
                e.target.value = '';
              }}
            />
            <div className="flex flex-col items-center gap-2">
              <Upload className="w-6 h-6 text-cyan-400" />
              <div className="text-xs text-slate-200 font-medium">
                Drop a <code className="text-cyan-300">.csv</code>,{' '}
                <code className="text-cyan-300">.tsv</code>, or{' '}
                <code className="text-cyan-300">.json</code> file here
              </div>
              <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="px-3 py-1.5 rounded-lg bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-500/40 text-xs font-medium text-cyan-200 transition-colors"
                >
                  Choose Local File
                </button>
                <button
                  type="button"
                  onClick={() => setPasteMode((p) => !p)}
                  className="px-3 py-1.5 rounded-lg bg-[#080C14] hover:bg-[#172033] border border-[#243044] text-xs text-slate-300 transition-colors"
                >
                  {pasteMode ? 'Hide Raw Paste' : 'Paste Raw CSV / JSON'}
                </button>
              </div>
            </div>
          </div>

          {pasteMode && (
            <div className="space-y-2 p-3 rounded-xl bg-[#0F1623] border border-[#1E293B]">
              <textarea
                rows={4}
                value={rawText}
                onChange={(e) => setRawText(e.target.value)}
                placeholder={'x,y,label\n-1.2,0.5,0\n1.4,-0.3,1'}
                className="w-full px-3 py-2 rounded-lg bg-[#080C14] border border-[#243044] focus:border-cyan-500 focus:outline-none font-mono text-xs text-slate-100"
              />
              <button
                type="button"
                onClick={() => {
                  try {
                    const parsed = parseDataText(rawText, 'pasted-data.csv');
                    applyParsedDataset(parsed);
                    setPasteMode(false);
                  } catch (err) {
                    setError(err instanceof Error ? err.message : 'Unable to parse text.');
                  }
                }}
                className="px-3 py-1.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-xs font-medium text-emerald-200"
              >
                Parse Pasted Text
              </button>
            </div>
          )}

          {/* Built-in Mini Datasets */}
          <div className="space-y-2">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Database className="w-3.5 h-3.5 text-emerald-400" />
              One-Click Sample Datasets
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
              {BUILTIN_DATASETS.map((b) => (
                <button
                  key={b.id}
                  type="button"
                  onClick={() => handleLoadBuiltin(b.id)}
                  className="text-left p-2.5 rounded-xl bg-[#0F1623] hover:bg-[#172033] border border-[#1E293B] hover:border-cyan-500/40 transition-colors"
                >
                  <div className="text-xs font-semibold text-slate-100">{b.label}</div>
                  <div className="text-[10px] text-slate-400 mt-0.5 leading-snug">
                    {b.subtitle}
                  </div>
                </button>
              ))}
            </div>
          </div>

          {error && (
            <div className="flex items-start gap-2 px-3 py-2 rounded-xl bg-rose-500/15 border border-rose-500/40 text-xs text-rose-200">
              <AlertCircle className="w-4 h-4 shrink-0 text-rose-400 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          {/* Column Mapper & Preview */}
          {dataset && (
            <div className="space-y-4 pt-2 border-t border-[#1E293B]">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-cyan-300">{dataset.name}</span>
                <span className="font-mono text-[11px] text-slate-400">
                  {dataset.rows.length} rows
                  {dataset.truncated ? ` (sampled from ${dataset.totalRowCount})` : ''} &bull;{' '}
                  {dataset.numericColumns.length}/{dataset.columns.length} numeric cols
                </span>
              </div>

              {schema === 'manifold' ? (
                <div className="space-y-3">
                  <div>
                    <div className="text-[11px] font-medium text-slate-300 mb-1.5">
                      Numeric Features (pick 2–{MAX_MANIFOLD_FEATURES}, selected:{' '}
                      <span className="text-cyan-300 font-mono">{featureCols.length}</span>)
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {dataset.numericColumns.map((col) => {
                        const checked = featureCols.includes(col);
                        return (
                          <button
                            key={col}
                            type="button"
                            onClick={() => toggleManifoldFeature(col)}
                            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs border transition-colors ${
                              checked
                                ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                                : 'bg-[#080C14] text-slate-400 border-[#243044]'
                            }`}
                          >
                            {checked && <Check className="w-3 h-3" />}
                            <span>{col}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <label className="space-y-1 text-xs">
                      <span className="text-slate-400 block">Color / Class Column (Optional)</span>
                      <select
                        value={labelCol}
                        onChange={(e) => setLabelCol(e.target.value)}
                        className="w-full px-2.5 py-1.5 rounded-lg bg-[#080C14] border border-[#243044] text-slate-200 text-xs"
                      >
                        <option value="">None (Uniform gradient)</option>
                        {dataset.columns.map((c) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        ))}
                      </select>
                    </label>

                    <label className="space-y-1 text-xs">
                      <span className="text-slate-400 block">Feature Scaling</span>
                      <select
                        value={normMode}
                        onChange={(e) => setNormMode(e.target.value as NormalizationMode)}
                        className="w-full px-2.5 py-1.5 rounded-lg bg-[#080C14] border border-[#243044] text-slate-200 text-xs"
                      >
                        <option value="zscore">Z-Score Standardization (Recommended)</option>
                        <option value="minmax">Min-Max Scale [-2, 2]</option>
                        <option value="none">Raw Unscaled Values</option>
                      </select>
                    </label>
                  </div>
                </div>
              ) : schema === 'roc' ? (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <label className="space-y-1 text-xs">
                    <span className="text-slate-400 block">Model Score / Probability Column</span>
                    <select
                      value={scoreCol}
                      onChange={(e) => setScoreCol(e.target.value)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-[#080C14] border border-[#243044] text-slate-200 text-xs"
                    >
                      {dataset.numericColumns.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-xs">
                    <span className="text-slate-400 block">Actual Binary Label Column (0 / 1)</span>
                    <select
                      value={labelCol}
                      onChange={(e) => setLabelCol(e.target.value)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-[#080C14] border border-[#243044] text-slate-200 text-xs"
                    >
                      {dataset.columns.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <label className="space-y-1 text-xs">
                    <span className="text-slate-400 block">Feature X (Horizontal)</span>
                    <select
                      value={xCol}
                      onChange={(e) => setXCol(e.target.value)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-[#080C14] border border-[#243044] text-slate-200 text-xs"
                    >
                      {dataset.numericColumns.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="space-y-1 text-xs">
                    <span className="text-slate-400 block">
                      {schema === 'target_xy' ? 'Target Y (Vertical)' : 'Feature Y (Vertical)'}
                    </span>
                    <select
                      value={yCol}
                      onChange={(e) => setYCol(e.target.value)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-[#080C14] border border-[#243044] text-slate-200 text-xs"
                    >
                      {dataset.numericColumns.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </label>

                  {schema === 'xy_label' && (
                    <label className="space-y-1 text-xs">
                      <span className="text-slate-400 block">Class Label Column</span>
                      <select
                        value={labelCol}
                        onChange={(e) => setLabelCol(e.target.value)}
                        className="w-full px-2.5 py-1.5 rounded-lg bg-[#080C14] border border-[#243044] text-slate-200 text-xs"
                      >
                        {dataset.columns.map((c) => (
                          <option key={c} value={c}>
                            {c}
                          </option>
                        ))}
                      </select>
                    </label>
                  )}

                  <label className="space-y-1 text-xs">
                    <span className="text-slate-400 block">Coordinate Scaling</span>
                    <select
                      value={normMode}
                      onChange={(e) => setNormMode(e.target.value as NormalizationMode)}
                      className="w-full px-2.5 py-1.5 rounded-lg bg-[#080C14] border border-[#243044] text-slate-200 text-xs"
                    >
                      <option value="zscore">Z-Score Standardization</option>
                      <option value="minmax">Min-Max Fit to Canvas</option>
                      <option value="none">Raw Coordinates (No Scaling)</option>
                    </select>
                  </label>
                </div>
              )}

              {/* Compact Table Preview */}
              <div className="rounded-xl border border-[#1E293B] overflow-x-auto bg-[#080C14]">
                <table className="w-full text-[11px] font-mono text-left">
                  <thead className="bg-[#0F1623] text-slate-300 border-b border-[#1E293B]">
                    <tr>
                      {previewColumns.map((c) => (
                        <th key={c} className="px-2.5 py-1.5 font-semibold truncate max-w-[120px]">
                          {c}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1E293B] text-slate-400">
                    {previewRows.map((row, rIdx) => (
                      <tr key={rIdx}>
                        {previewColumns.map((c) => (
                          <td key={c} className="px-2.5 py-1 truncate max-w-[120px]">
                            {row[c] === null ? 'null' : String(row[c])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="px-5 py-3.5 border-t border-[#1E293B] bg-[#0F1623] flex flex-wrap items-center justify-between gap-2">
          <div>
            {hasActiveImport && (
              <button
                type="button"
                onClick={() => {
                  onRestoreSynthetic();
                  onClose();
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#080C14] hover:bg-[#172033] border border-[#243044] text-xs text-amber-300"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Restore Synthetic Data</span>
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="px-3 py-1.5 rounded-lg bg-[#080C14] hover:bg-[#172033] border border-[#243044] text-xs text-slate-300"
            >
              Cancel
            </button>
            <button
              type="button"
              disabled={!dataset}
              onClick={handleApplyToCanvas}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 disabled:opacity-40 disabled:pointer-events-none border border-emerald-500/40 text-xs font-semibold text-emerald-200 transition-colors"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>Apply to Canvas</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
