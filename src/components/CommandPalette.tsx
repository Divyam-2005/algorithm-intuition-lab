import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Search, X } from 'lucide-react';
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
  onSelect: (id: TabId) => void;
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
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setCursor(0);
      window.setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (it) =>
        it.shortLabel.toLowerCase().includes(q) ||
        it.title.toLowerCase().includes(q) ||
        it.category.toLowerCase().includes(q) ||
        it.keywords.toLowerCase().includes(q)
    );
  }, [items, query]);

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
      onSelect(filtered[cursor]!.id);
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
            placeholder="Search 20 labs by name or concept (e.g. taylor, roc, attention, diffusion, q-learning)..."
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
              No matching visualization labs found.
            </div>
          ) : (
            filtered.map((item, idx) => {
              const selected = idx === cursor;
              const isCurrent = item.id === activeTab;
              return (
                <button
                  key={item.id}
                  type="button"
                  onMouseEnter={() => setCursor(idx)}
                  onClick={() => {
                    onSelect(item.id);
                    onClose();
                  }}
                  className={`w-full flex items-center justify-between gap-3 px-3 py-2.5 rounded-xl text-left border transition-colors ${
                    selected
                      ? 'bg-cyan-500/15 border-cyan-500/45 text-white'
                      : 'bg-transparent border-transparent text-slate-300 hover:bg-[#172033]'
                  }`}
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <div
                      className={`p-2 rounded-lg border ${
                        selected
                          ? 'bg-cyan-500/20 border-cyan-400/40 text-cyan-300'
                          : 'bg-[#0D1320] border-[#1F2937] text-slate-400'
                      }`}
                    >
                      {item.icon}
                    </div>
                    <div className="min-w-0">
                      <div className="text-xs font-semibold truncate">{item.shortLabel}</div>
                      <div className="text-[11px] text-slate-400 truncate">{item.title}</div>
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    {isCurrent && (
                      <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-500/35 text-[10px] text-emerald-300 font-mono">
                        Active
                      </span>
                    )}
                    <span className="text-[10px] px-2 py-0.5 rounded bg-[#090D16] border border-[#1F2937] text-slate-400">
                      {item.category}
                    </span>
                  </div>
                </button>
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
