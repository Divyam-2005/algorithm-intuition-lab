import React, { useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Search, X } from 'lucide-react';
import type { LabTheory } from '../theory/types';
import type { TabId } from '../utils/urlState';

export interface CommandLabItem {
  id: TabId;
  shortLabel: string;
  title: string;
  category: string;
  keywords: string;
  icon: React.ReactNode;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  items: CommandLabItem[];
  activeTab: TabId;
  onSelect: (id: TabId, openTheory?: boolean) => void;
}

interface MatchedResult {
  item: CommandLabItem;
  matchedTheoryHint: string | null;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  open,
  onClose,
  items,
  activeTab,
  onSelect,
}) => {
  const [query, setQuery] = useState('');
  const [cursor, setCursor] = useState(0);
  const [theories, setTheories] = useState<Partial<Record<TabId, LabTheory>>>({});
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) return;
    setQuery('');
    setCursor(0);
    window.setTimeout(() => inputRef.current?.focus(), 10);

    // Lazy-load theory metadata for deep equation/concept/pitfall search
    if (Object.keys(theories).length === 0) {
      Promise.all([import('../theory/labs1to10'), import('../theory/labs11to20')])
        .then(([m1, m2]) => {
          setTheories({ ...m1.LABS_1_TO_10_THEORY, ...m2.LABS_11_TO_20_THEORY });
        })
        .catch(() => {
          // Ignore if theory preload fails
        });
    }
  }, [open, theories]);

  const filtered: MatchedResult[] = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) {
      return items.map((item) => ({ item, matchedTheoryHint: null }));
    }

    const out: MatchedResult[] = [];
    for (const it of items) {
      const basicMatch =
        it.shortLabel.toLowerCase().includes(q) ||
        it.title.toLowerCase().includes(q) ||
        it.category.toLowerCase().includes(q) ||
        it.keywords.toLowerCase().includes(q);

      const th = theories[it.id];
      let theoryHint: string | null = null;
      if (th) {
        const hitForm = th.formulations.find(
          (f) =>
            f.heading.toLowerCase().includes(q) ||
            f.latex.toLowerCase().includes(q) ||
            f.explanation.toLowerCase().includes(q)
        );
        const hitPitfall = th.pitfalls.find(
          (p) => p.title.toLowerCase().includes(q) || p.detail.toLowerCase().includes(q)
        );
        const hitIntuition = th.intuition.find((line) => line.toLowerCase().includes(q));

        if (hitForm) theoryHint = `Equation: ${hitForm.heading}`;
        else if (hitPitfall) theoryHint = `Pitfall: ${hitPitfall.title}`;
        else if (hitIntuition) theoryHint = `Concept match in Theory`;
      }

      if (basicMatch || theoryHint) {
        out.push({ item: it, matchedTheoryHint: theoryHint });
      }
    }
    return out;
  }, [items, query, theories]);

  useEffect(() => {
    setCursor(0);
  }, [query]);

  if (!open) return null;

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      setCursor((c) => Math.min(Math.max(0, filtered.length - 1), c + 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setCursor((c) => Math.max(0, c - 1));
    } else if (e.key === 'Enter' && filtered[cursor]) {
      e.preventDefault();
      const match = filtered[cursor]!;
      onSelect(match.item.id, Boolean(match.matchedTheoryHint));
      onClose();
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center pt-[12vh] px-4 bg-black/65 backdrop-blur-sm"
      onMouseDown={onClose}
    >
      <div
        className="w-full max-w-xl rounded-2xl bg-[#111827] border border-[#263246] shadow-2xl overflow-hidden"
        onMouseDown={(e) => e.stopPropagation()}
        onKeyDown={handleKeyDown}
      >
        <div className="flex items-center gap-2.5 px-4 py-3 border-b border-[#1F2937] bg-[#0D1320]">
          <Search className="w-4 h-4 text-cyan-400 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search labs, equations, or pitfalls (e.g. Bellman, Cauchy-Riemann, vanishing, imbalance)..."
            className="flex-1 bg-transparent text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded-md text-slate-400 hover:text-slate-200 hover:bg-[#192338]"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="max-h-[54vh] overflow-y-auto p-2 space-y-1">
          {filtered.length === 0 ? (
            <div className="py-8 text-center text-xs text-slate-500">
              No matching visualization labs or theory concepts found.
            </div>
          ) : (
            filtered.map(({ item, matchedTheoryHint }, idx) => {
              const selected = idx === cursor;
              const isCurrent = item.id === activeTab;
              return (
                <div
                  key={item.id}
                  onMouseEnter={() => setCursor(idx)}
                  className={`w-full flex items-center justify-between gap-2 px-3 py-2.5 rounded-xl border transition-colors ${
                    selected
                      ? 'bg-cyan-500/15 border-cyan-500/45 text-white'
                      : 'bg-transparent border-transparent text-slate-300 hover:bg-[#172033]'
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => {
                      onSelect(item.id, Boolean(matchedTheoryHint));
                      onClose();
                    }}
                    className="flex-1 flex items-center gap-3 min-w-0 text-left"
                  >
                    <div
                      className={`p-2 rounded-lg border shrink-0 ${
                        selected
                          ? 'bg-cyan-500/20 border-cyan-400/40 text-cyan-300'
                          : 'bg-[#0D1320] border-[#1F2937] text-slate-400'
                      }`}
                    >
                      {item.icon}
                    </div>
                    <div className="min-w-0">
                      <div className="text-xs font-semibold truncate">{item.shortLabel}</div>
                      <div className="text-[11px] text-slate-400 truncate">
                        {matchedTheoryHint ? (
                          <span className="text-amber-300">{matchedTheoryHint}</span>
                        ) : (
                          item.title
                        )}
                      </div>
                    </div>
                  </button>

                  <div className="flex items-center gap-1.5 shrink-0">
                    {isCurrent && (
                      <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-500/35 text-[10px] text-emerald-300 font-mono">
                        Active
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={() => {
                        onSelect(item.id, true);
                        onClose();
                      }}
                      className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[#090D16] hover:bg-amber-500/20 border border-[#1F2937] hover:border-amber-500/40 text-[10px] text-amber-300 transition-colors"
                      title="Open Lab + Theory Drawer"
                    >
                      <BookOpen className="w-3 h-3" />
                      Theory
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>

        <div className="px-4 py-2 border-t border-[#1F2937] bg-[#0D1320] flex items-center justify-between text-[10px] text-slate-500 font-mono">
          <span>↑↓ Navigate &bull; Enter Open &bull; Esc Close</span>
          <span>Ctrl + K</span>
        </div>
      </div>
    </div>
  );
};
