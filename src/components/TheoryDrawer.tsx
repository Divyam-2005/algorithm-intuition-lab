import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Cpu,
  FlaskConical,
  Lightbulb,
  Maximize2,
  Minimize2,
  Play,
  Sigma,
  X,
} from 'lucide-react';
import type { LabTheory } from '../theory/types';
import type { TabId } from '../utils/urlState';
import { MathBlock } from './MathBlock';

interface TheoryDrawerProps {
  open: boolean;
  activeTab: TabId;
  onClose: () => void;
  onTryInCanvas?: () => void;
}

const LABS_1_TO_10_IDS = new Set<TabId>([
  'graph',
  'optimizer',
  'linalg',
  'classification',
  'clustering',
  'pca',
  'biasvar',
  'trees',
  'svm',
  'probability',
]);

let katexCssLoaded = false;

export const TheoryDrawer: React.FC<TheoryDrawerProps> = ({
  open,
  activeTab,
  onClose,
  onTryInCanvas,
}) => {
  const [wideMode, setWideMode] = useState(false);
  const [theory, setTheory] = useState<LabTheory | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!open) return;

    let cancelled = false;
    setLoading(true);

    const loadTheory = async () => {
      try {
        if (!katexCssLoaded) {
          await import('katex/dist/katex.min.css');
          katexCssLoaded = true;
        }
        const mod = LABS_1_TO_10_IDS.has(activeTab)
          ? await import('../theory/labs1to10')
          : await import('../theory/labs11to20');

        const map =
          'LABS_1_TO_10_THEORY' in mod
            ? mod.LABS_1_TO_10_THEORY
            : mod.LABS_11_TO_20_THEORY;

        if (!cancelled) {
          setTheory(map[activeTab] ?? null);
          setLoading(false);
        }
      } catch {
        if (!cancelled) {
          setTheory(null);
          setLoading(false);
        }
      }
    };

    loadTheory();
    return () => {
      cancelled = true;
    };
  }, [open, activeTab]);

  if (!open) return null;

  const widthClass = wideMode ? 'lg:w-[680px]' : 'lg:w-[420px]';

  return (
    <aside
      className={`fixed inset-y-0 right-0 z-40 w-full sm:w-[460px] lg:static lg:z-auto ${widthClass} shrink-0 bg-[#0D1320] border-l border-[#1F2937] flex flex-col h-full shadow-2xl transition-all duration-200`}
    >
      {/* Drawer Header */}
      <div className="shrink-0 px-4 py-3 bg-[#111827] border-b border-[#1F2937] flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <div className="p-1.5 rounded-lg bg-cyan-500/15 border border-cyan-500/35 text-cyan-300">
            <BookOpen className="w-4 h-4" />
          </div>
          <div className="min-w-0">
            <div className="text-xs font-bold text-white truncate">
              Theory &amp; Mathematical Foundations
            </div>
            <div className="text-[10px] text-slate-400 truncate">
              {theory ? theory.category : 'Loading module...'}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setWideMode((w) => !w)}
            className="hidden lg:inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] text-slate-300 hover:bg-[#192338] border border-[#263246]"
            title={wideMode ? 'Docked Split-View (420px)' : 'Wide Reading Mode (680px)'}
          >
            {wideMode ? (
              <>
                <Minimize2 className="w-3.5 h-3.5 text-cyan-400" />
                <span>420px</span>
              </>
            ) : (
              <>
                <Maximize2 className="w-3.5 h-3.5 text-cyan-400" />
                <span>680px</span>
              </>
            )}
          </button>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-[#192338]"
            title="Close Theory Drawer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Drawer Content */}
      <div className="flex-1 overflow-y-auto p-4 space-y-5">
        {loading ? (
          <div className="py-12 flex items-center justify-center text-xs font-mono text-slate-400 gap-2">
            <span className="w-2 h-2 rounded-full bg-cyan-400 animate-ping" />
            Loading KaTeX &amp; theory module...
          </div>
        ) : !theory ? (
          <div className="py-12 text-center text-xs text-slate-500">
            Theory content unavailable for this lab.
          </div>
        ) : (
          <>
            {/* Title Banner */}
            <div className="pb-3 border-b border-[#1F2937]">
              <h2 className="text-base font-bold text-white">{theory.title}</h2>
              <p className="text-xs text-cyan-300 mt-0.5">{theory.subtitle}</p>
            </div>

            {/* 1. Core Intuition */}
            <section className="space-y-2">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Lightbulb className="w-3.5 h-3.5 text-amber-400" />
                Geometric &amp; Conceptual Intuition
              </h3>
              <ul className="space-y-2">
                {theory.intuition.map((line, i) => (
                  <li
                    key={i}
                    className="flex items-start gap-2 text-xs text-slate-200 leading-relaxed bg-[#111827] border border-[#1F2937] rounded-lg p-2.5"
                  >
                    <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 mt-1.5 shrink-0" />
                    <span>{line}</span>
                  </li>
                ))}
              </ul>
            </section>

            {/* 2. Mathematical Formulations */}
            <section className="space-y-3">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Sigma className="w-3.5 h-3.5 text-cyan-400" />
                Mathematical Formulations
              </h3>
              {theory.formulations.map((form, i) => (
                <div
                  key={i}
                  className="rounded-xl bg-[#111827] border border-[#1F2937] p-3 space-y-2"
                >
                  <div className="text-xs font-semibold text-cyan-200">{form.heading}</div>
                  <div className="px-3 py-2 rounded-lg bg-[#090D16] border border-[#1F2937] overflow-x-auto">
                    <MathBlock latex={form.latex} displayMode />
                  </div>
                  <p className="text-xs text-slate-300 leading-relaxed">{form.explanation}</p>
                  {form.symbols.length > 0 && (
                    <div className="pt-1.5 border-t border-[#1F2937] space-y-1">
                      {form.symbols.map((sym, si) => (
                        <div key={si} className="flex items-baseline gap-2 text-[11px]">
                          <span className="shrink-0 px-1.5 py-0.5 rounded bg-[#090D16] border border-[#1F2937] text-cyan-300 font-mono">
                            <MathBlock latex={sym.symbol} displayMode={false} />
                          </span>
                          <span className="text-slate-400">{sym.meaning}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ))}
            </section>

            {/* 3. Algorithm & Complexity */}
            <section className="space-y-2">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-emerald-400" />
                Algorithm &amp; Complexity
              </h3>
              <div className="rounded-xl bg-[#111827] border border-[#1F2937] p-3 space-y-2.5">
                <ol className="space-y-1.5 text-xs text-slate-200 list-decimal list-inside">
                  {theory.algorithm.steps.map((st, idx) => (
                    <li key={idx} className="leading-relaxed">
                      {st}
                    </li>
                  ))}
                </ol>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-2 border-t border-[#1F2937] text-[11px] font-mono">
                  <div className="p-2 rounded-lg bg-[#090D16] border border-[#1F2937]">
                    <div className="text-[10px] text-slate-400">Time Complexity</div>
                    <div className="text-cyan-300 mt-0.5">{theory.algorithm.timeComplexity}</div>
                  </div>
                  <div className="p-2 rounded-lg bg-[#090D16] border border-[#1F2937]">
                    <div className="text-[10px] text-slate-400">Space Complexity</div>
                    <div className="text-emerald-300 mt-0.5">{theory.algorithm.spaceComplexity}</div>
                  </div>
                </div>
                <div className="pt-1">
                  <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold mb-1">
                    Key Assumptions
                  </div>
                  <ul className="space-y-1 text-[11px] text-slate-400">
                    {theory.algorithm.assumptions.map((a, ai) => (
                      <li key={ai} className="flex items-start gap-1.5">
                        <CheckCircle2 className="w-3 h-3 text-emerald-400 mt-0.5 shrink-0" />
                        <span>{a}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            </section>

            {/* 4. Guided Canvas Experiments */}
            <section className="space-y-2">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <FlaskConical className="w-3.5 h-3.5 text-purple-400" />
                Guided Canvas Experiments
              </h3>
              {theory.experiments.map((exp, idx) => (
                <div
                  key={idx}
                  className="rounded-xl bg-[#111827] border border-[#1F2937] p-3 space-y-1.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="text-xs font-medium text-white">{exp.prompt}</div>
                    {exp.actionLabel && onTryInCanvas && (
                      <button
                        type="button"
                        onClick={onTryInCanvas}
                        className="shrink-0 inline-flex items-center gap-1 px-2 py-0.5 rounded bg-cyan-500/20 hover:bg-cyan-500/30 border border-cyan-500/40 text-[10px] font-medium text-cyan-200"
                      >
                        <Play className="w-2.5 h-2.5" />
                        {exp.actionLabel}
                      </button>
                    )}
                  </div>
                  <p className="text-[11px] text-emerald-300 leading-relaxed">
                    Observe: {exp.expectedObservation}
                  </p>
                </div>
              ))}
            </section>

            {/* 5. Common Pitfalls & Exam Traps */}
            <section className="space-y-2 pb-4">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <AlertTriangle className="w-3.5 h-3.5 text-rose-400" />
                Common Pitfalls &amp; Interview Traps
              </h3>
              {theory.pitfalls.map((pit, idx) => (
                <div
                  key={idx}
                  className="rounded-xl bg-rose-500/10 border border-rose-500/30 p-3 space-y-1"
                >
                  <div className="text-xs font-semibold text-rose-200">{pit.title}</div>
                  <p className="text-[11px] text-slate-300 leading-relaxed">{pit.detail}</p>
                </div>
              ))}
            </section>
          </>
        )}
      </div>
    </aside>
  );
};
