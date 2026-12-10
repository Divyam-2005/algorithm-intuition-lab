import React, { useEffect, useMemo, useState } from 'react';
import { Check, Code2, Copy, Download, Sparkles, X } from 'lucide-react';
import { useLabMetrics } from '../challenges/challengeBus';
import { generatePythonCode } from '../codegen/pythonGenerator';
import { useTheme } from '../context/ThemeContext';

interface PythonCodeModalProps {
  open: boolean;
  onClose: () => void;
  labId: number;
  labTitle: string;
}

export const PythonCodeModal: React.FC<PythonCodeModalProps> = ({
  open,
  onClose,
  labId,
  labTitle,
}) => {
  const { isLight } = useTheme();
  const metrics = useLabMetrics(labId);
  const [copied, setCopied] = useState(false);

  const snippet = useMemo(() => generatePythonCode(labId, metrics), [labId, metrics]);
  const codeLines = useMemo(() => snippet.code.trimEnd().split('\n'), [snippet.code]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  const handleCopy = async () => {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(snippet.code);
      }
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard permission errors
    }
  };

  const handleDownload = () => {
    const blob = new Blob([snippet.code], { type: 'text/x-python;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = snippet.filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.setTimeout(() => URL.revokeObjectURL(url), 1500);
  };

  const metricSummary = Object.entries(metrics)
    .slice(0, 4)
    .map(([k, v]) => `${k}=${typeof v === 'number' ? Number(v.toFixed(3)) : String(v)}`)
    .join(' • ');

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-3 sm:p-6"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className={`w-full max-w-3xl max-h-[88vh] flex flex-col rounded-2xl border shadow-2xl overflow-hidden ${
          isLight
            ? 'bg-white border-slate-300 text-slate-900'
            : 'bg-[#0B101B] border-[#243044] text-slate-100'
        }`}
      >
        {/* Header */}
        <div
          className={`px-5 py-3.5 border-b flex items-center justify-between gap-3 ${
            isLight ? 'bg-slate-50 border-slate-200' : 'bg-[#0F1623] border-[#1E293B]'
          }`}
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <div
              className={`w-8 h-8 rounded-xl border flex items-center justify-center shrink-0 ${
                isLight
                  ? 'bg-sky-50 border-sky-200 text-sky-700'
                  : 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
              }`}
            >
              <Code2 className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <h2 className="text-sm font-semibold truncate">
                  Export to Python &mdash; {labTitle}
                </h2>
                <span
                  className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                    isLight
                      ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                      : 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40'
                  }`}
                >
                  {snippet.library}
                </span>
              </div>
              <p className={`text-[11px] font-mono truncate ${isLight ? 'text-slate-500' : 'text-slate-400'}`}>
                {snippet.filename}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className={`p-1.5 rounded-lg transition-colors ${
              isLight ? 'text-slate-500 hover:bg-slate-200' : 'text-slate-400 hover:bg-[#182234] hover:text-white'
            }`}
            aria-label="Close Python Code Modal"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Live Telemetry Sync Banner */}
        <div
          className={`px-5 py-2 border-b text-[11px] flex items-center justify-between gap-2 ${
            isLight
              ? 'bg-sky-50/70 border-slate-200 text-slate-700'
              : 'bg-[#090D16] border-[#1E293B] text-slate-300'
          }`}
        >
          <span className="inline-flex items-center gap-1.5 font-medium shrink-0">
            <Sparkles className={`w-3.5 h-3.5 ${isLight ? 'text-sky-600' : 'text-cyan-400'}`} />
            Synced Live Parameters:
          </span>
          <span className="font-mono truncate">
            {metricSummary || 'Using default lab hyperparameters'}
          </span>
        </div>

        {/* Code Display */}
        <div
          className={`flex-1 min-h-0 overflow-auto p-4 font-mono text-xs leading-relaxed ${
            isLight ? 'bg-[#FAFAFA] text-slate-800' : 'bg-[#080C14] text-slate-200'
          }`}
        >
          <table className="w-full border-collapse">
            <tbody>
              {codeLines.map((line, idx) => (
                <tr key={idx} className={isLight ? 'hover:bg-slate-100/80' : 'hover:bg-slate-800/30'}>
                  <td
                    className={`select-none pr-4 text-right w-9 align-top ${
                      isLight ? 'text-slate-400' : 'text-slate-600'
                    }`}
                  >
                    {idx + 1}
                  </td>
                  <td className="whitespace-pre">{line}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Footer Actions */}
        <div
          className={`px-5 py-3 border-t flex items-center justify-between gap-2 ${
            isLight ? 'bg-slate-50 border-slate-200' : 'bg-[#0F1623] border-[#1E293B]'
          }`}
        >
          <span className={`text-[11px] ${isLight ? 'text-slate-500' : 'text-slate-400'}`}>
            Runnable standalone script synced with current canvas state
          </span>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium transition-colors ${
                copied
                  ? 'bg-emerald-500/20 text-emerald-400 border-emerald-500/45'
                  : isLight
                    ? 'bg-white hover:bg-slate-100 text-slate-800 border-slate-300'
                    : 'bg-[#090D16] hover:bg-[#172033] text-slate-200 border-[#263246]'
              }`}
            >
              {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copied ? 'Copied!' : 'Copy Code'}</span>
            </button>

            <button
              type="button"
              onClick={handleDownload}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg border text-xs font-semibold transition-colors ${
                isLight
                  ? 'bg-sky-600 hover:bg-sky-700 text-white border-sky-700'
                  : 'bg-cyan-500/20 hover:bg-cyan-500/30 text-cyan-200 border-cyan-500/45'
              }`}
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download .py</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
