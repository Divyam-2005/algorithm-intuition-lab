import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowUpRight, BookMarked, Search, X } from 'lucide-react';
import type { LabTheory } from '../theory/types';
import type { TabId } from '../utils/urlState';
import { MathBlock } from './MathBlock';

interface StudyHandbookModalProps {
  open: boolean;
  onClose: () => void;
  activeTab: TabId;
  onOpenLabWithTheory: (tab: TabId) => void;
}

const HANDBOOK_CATEGORIES: Array<{ label: string; ids: TabId[] }> = [
  { label: 'Calculus & Signals', ids: ['graph', 'complex', 'taylor'] },
  { label: 'Linear Algebra', ids: ['linalg', 'pca'] },
  { label: 'Probability & Metrics', ids: ['probability', 'roc'] },
  {
    label: 'Core Machine Learning',
    ids: ['optimizer', 'classification', 'clustering', 'biasvar', 'trees', 'svm', 'manifold'],
  },
  {
    label: 'Deep Learning, GenAI & AI',
    ids: ['backprop', 'cnn', 'attention', 'diffusion', 'search', 'rl'],
  },
];

export const StudyHandbookModal: React.FC<StudyHandbookModalProps> = ({
  open,
  onClose,
  activeTab,
  onOpenLabWithTheory,
}) => {
  const [query, setQuery] = useState('');
  const [theories, setTheories] = useState<Partial<Record<TabId, LabTheory>>>({});
  const [loading, setLoading] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setQuery('');
    window.setTimeout(() => inputRef.current?.focus(), 20);

    let cancelled = false;
    setLoading(true);
    Promise.all([
      import('katex/dist/katex.min.css'),
      import('../theory/labs1to10'),
      import('../theory/labs11to20'),
    ])
      .then(([, m1, m2]) => {
        if (!cancelled) {
          setTheories({ ...m1.LABS_1_TO_10_THEORY, ...m2.LABS_11_TO_20_THEORY });
          setLoading(false);
        }
      })
      .catch(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const matchesQuery = useMemo(() => {
    const q = query.trim().toLowerCase();
    return (t: LabTheory): boolean => {
      if (!q) return true;
      if (
        t.title.toLowerCase().includes(q) ||
        t.subtitle.toLowerCase().includes(q) ||
        t.category.toLowerCase().includes(q)
      ) {
        return true;
      }
      if (t.intuition.some((line) => line.toLowerCase().includes(q))) return true;
      if (
        t.formulations.some(
          (f) =>
            f.heading.toLowerCase().includes(q) ||
            f.latex.toLowerCase().includes(q) ||
            f.explanation.toLowerCase().includes(q)
        )
      ) {
        return true;
      }
      if (
        t.pitfalls.some(
          (p) => p.title.toLowerCase().includes(q) || p.detail.toLowerCase().includes(q)
        )
      ) {
        return true;
      }
      return false;
    };
  }, [query]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-sm"
      onMouseDown={onClose}
    >
      <div
        className="w-full max-w-5xl max-h-[88vh] rounded-2xl bg-[#0D1320] border border-[#263246] shadow-2xl flex flex-col overflow-hidden"
        onMouseDown={(e) => e.stopPropagation()}
      >
        {/* Modal Header */}
        <div className="shrink-0 px-5 py-3.5 bg-[#111827] border-b border-[#1F2937] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-amber-500/15 border border-amber-500/35 text-amber-300">
              <BookMarked className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-sm font-bold text-white">
                Algorithm Intuition Study Handbook (20 Chapters)
              </h2>
              <p className="text-[11px] text-slate-400">
                Browse mathematical formulations, intuition summaries, and jump directly into any lab + theory view.
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-[#192338]"
            title="Close Handbook"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Search Bar */}
        <div className="shrink-0 px-5 py-2.5 bg-[#111827]/70 border-b border-[#1F2937] flex items-center gap-2.5">
          <Search className="w-4 h-4 text-cyan-400 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter chapters by concept, theorem, or equation (e.g. Bellman, Cauchy-Riemann, Simpson, KL, Adam)..."
            className="flex-1 bg-transparent text-xs sm:text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none"
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery('')}
              className="text-[11px] text-slate-400 hover:text-slate-200"
            >
              Clear
            </button>
          )}
        </div>

        {/* Chapters Grid */}
        <div className="flex-1 overflow-y-auto p-5 space-y-6">
          {loading ? (
            <div className="py-16 flex items-center justify-center text-xs font-mono text-slate-400 gap-2">
              <span className="w-2 h-2 rounded-full bg-amber-400 animate-ping" />
              Loading 20-chapter Study Handbook...
            </div>
          ) : (
            HANDBOOK_CATEGORIES.map((cat) => {
              const items = cat.ids
                .map((id) => theories[id])
                .filter((t): t is LabTheory => Boolean(t)).filter((t) => matchesQuery(t));

              if (items.length === 0) return null;

              return (
                <section key={cat.label} className="space-y-3">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-cyan-300 border-b border-[#1F2937] pb-1.5">
                    {cat.label} ({items.length})
                  </h3>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {items.map((chap) => {
                      const isCurrent = chap.id === activeTab;
                      const keyEq = chap.formulations[0];
                      return (
                        <div
                          key={chap.id}
                          className={`rounded-xl bg-[#111827] border p-4 flex flex-col justify-between gap-3 transition-colors ${
                            isCurrent
                              ? 'border-cyan-500/50 bg-cyan-500/5'
                              : 'border-[#1F2937] hover:border-[#334155]'
                          }`}
                        >
                          <div className="space-y-2">
                            <div className="flex items-start justify-between gap-2">
                              <div>
                                <h4 className="text-xs font-bold text-white">{chap.title}</h4>
                                <p className="text-[11px] text-slate-400 mt-0.5">{chap.subtitle}</p>
                              </div>
                              {isCurrent && (
                                <span className="shrink-0 px-1.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-500/35 text-[10px] font-mono text-emerald-300">
                                  Active
                                </span>
                              )}
                            </div>

                            <p className="text-[11px] text-slate-300 leading-relaxed line-clamp-2">
                              {chap.intuition[0]}
                            </p>

                            {keyEq && (
                              <div className="px-2.5 py-1.5 rounded-lg bg-[#090D16] border border-[#1F2937] overflow-x-auto text-xs">
                                <MathBlock latex={keyEq.latex} displayMode={false} />
                              </div>
                            )}
                          </div>

                          <div className="flex items-center justify-between pt-2 border-t border-[#1F2937]">
                            <span className="text-[10px] font-mono text-slate-500 truncate max-w-[55%]">
                              {chap.algorithm.timeComplexity}
                            </span>
                            <button
                              type="button"
                              onClick={() => {
                                onOpenLabWithTheory(chap.id);
                                onClose();
                              }}
                              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/40 text-[11px] font-medium text-cyan-200 transition-colors"
                            >
                              Open Lab + Theory
                              <ArrowUpRight className="w-3 h-3" />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </section>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
