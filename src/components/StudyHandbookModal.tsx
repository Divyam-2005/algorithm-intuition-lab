import React, { useEffect, useMemo, useState } from 'react';
import {
  Award,
  BookMarked,
  BookOpen,
  CheckCircle2,
  Clock,
  Compass,
  FlaskConical,
  Play,
  Route,
  Search,
  Sparkles,
  Target,
  X,
} from 'lucide-react';
import { useCompletedChallenges, useVisitedLabs } from '../challenges/challengeBus';
import { LAB_CHALLENGES, LEARNING_PATHS } from '../challenges/challengesData';
import { LAB_NUM_TO_TAB_ID, TAB_ID_TO_LAB_NUM } from '../challenges/types';
import type { LabTheory } from '../theory/types';
import type { TabId } from '../utils/urlState';
import type { TheoryDrawerMode } from './TheoryDrawer';

interface StudyHandbookModalProps {
  open: boolean;
  onClose: () => void;
  activeTab: TabId;
  onOpenLabWithTheory: (tab: TabId, mode?: TheoryDrawerMode) => void;
}

type HandbookTab = 'index' | 'paths';

interface HandbookCategoryGroup {
  label: string;
  accent: string;
  tabs: TabId[];
}

const HANDBOOK_CATEGORIES: HandbookCategoryGroup[] = [
  {
    label: 'Math & Optimization',
    accent: 'text-cyan-300 border-cyan-500/30 bg-cyan-500/10',
    tabs: ['graph', 'optimizer', 'linalg', 'complex', 'taylor'],
  },
  {
    label: 'Core Machine Learning',
    accent: 'text-emerald-300 border-emerald-500/30 bg-emerald-500/10',
    tabs: ['classification', 'clustering', 'pca', 'biasvar'],
  },
  {
    label: 'Trees, Margins & Deep Learning',
    accent: 'text-violet-300 border-violet-500/30 bg-violet-500/10',
    tabs: ['trees', 'svm', 'backprop'],
  },
  {
    label: 'Probability, Search & Eval',
    accent: 'text-amber-300 border-amber-500/30 bg-amber-500/10',
    tabs: ['probability', 'search', 'roc', 'manifold'],
  },
  {
    label: 'Modern Neural, GenAI & RL',
    accent: 'text-rose-300 border-rose-500/30 bg-rose-500/10',
    tabs: ['cnn', 'attention', 'diffusion', 'rl'],
  },
];

export const StudyHandbookModal: React.FC<StudyHandbookModalProps> = ({
  open,
  onClose,
  activeTab,
  onOpenLabWithTheory,
}) => {
  const [handbookTab, setHandbookTab] = useState<HandbookTab>('index');
  const [query, setQuery] = useState('');
  const [allTheory, setAllTheory] = useState<Partial<Record<TabId, LabTheory>>>({});
  const [loading, setLoading] = useState(false);

  const completedMap = useCompletedChallenges();
  const visitedLabs = useVisitedLabs();

  const visitedSet = useMemo(() => new Set(visitedLabs), [visitedLabs]);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;

    if (Object.keys(allTheory).length >= 20) return;

    setLoading(true);
    Promise.all([import('../theory/labs1to10'), import('../theory/labs11to20')])
      .then(([modA, modB]) => {
        if (cancelled) return;
        setAllTheory({
          ...modA.LABS_1_TO_10_THEORY,
          ...modB.LABS_11_TO_20_THEORY,
        });
        setLoading(false);
      })
      .catch(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [open, allTheory]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  const challengesByLab = useMemo(() => {
    const map = new Map<number, typeof LAB_CHALLENGES>();
    for (const ch of LAB_CHALLENGES) {
      const list = map.get(ch.labId) ?? [];
      list.push(ch);
      map.set(ch.labId, list);
    }
    return map;
  }, []);

  const totalCompletedChallenges = useMemo(
    () => LAB_CHALLENGES.filter((ch) => completedMap[ch.id] !== undefined).length,
    [completedMap]
  );

  const normalizedQuery = query.trim().toLowerCase();

  const matchesQuery = (tab: TabId): boolean => {
    if (!normalizedQuery) return true;
    const labNum = TAB_ID_TO_LAB_NUM[tab];
    const th = allTheory[tab];
    const haystack = [
      String(labNum),
      `lab ${labNum}`,
      tab,
      th?.title ?? '',
      th?.subtitle ?? '',
      th?.category ?? '',
      ...(th?.intuition ?? []),
      ...(th?.formulations.map((f) => f.heading) ?? []),
    ]
      .join(' ')
      .toLowerCase();
    return haystack.includes(normalizedQuery);
  };

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-3 sm:p-6"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-5xl max-h-[90vh] flex flex-col rounded-2xl bg-[#0B101B] border border-[#243044] shadow-2xl overflow-hidden">
        {/* Modal Header */}
        <div className="px-4 sm:px-6 py-4 border-b border-[#1E293B] bg-[#0F1623] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-cyan-500/15 border border-cyan-500/40 flex items-center justify-center text-cyan-300">
              <BookMarked className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-base sm:text-lg font-semibold text-slate-100 leading-tight">
                Algorithm Intuition Study Handbook
              </h2>
              <p className="text-xs text-slate-400">
                20 mathematical labs &bull; {totalCompletedChallenges}/{LAB_CHALLENGES.length} challenges verified &bull;{' '}
                {visitedLabs.length}/20 labs explored
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {/* Segmented Mode Switch */}
            <div className="inline-flex p-0.5 rounded-xl bg-[#080C14] border border-[#1E293B]">
              <button
                type="button"
                onClick={() => setHandbookTab('index')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  handbookTab === 'index'
                    ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/40'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                <BookOpen className="w-3.5 h-3.5" />
                <span>20-Chapter Index</span>
              </button>
              <button
                type="button"
                onClick={() => setHandbookTab('paths')}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  handbookTab === 'paths'
                    ? 'bg-emerald-500/20 text-emerald-200 border border-emerald-500/40'
                    : 'text-slate-400 hover:text-slate-200 border border-transparent'
                }`}
              >
                <Route className="w-3.5 h-3.5" />
                <span>Learning Paths</span>
                <span className="px-1.5 py-0.2 rounded-full bg-emerald-500/20 text-emerald-300 text-[10px]">
                  4
                </span>
              </button>
            </div>

            <button
              type="button"
              onClick={onClose}
              className="p-2 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-[#182234] transition-colors"
              aria-label="Close Study Handbook"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 min-h-0 overflow-y-auto p-4 sm:p-6 space-y-6">
          {handbookTab === 'index' ? (
            <>
              {/* Search Bar */}
              <div className="relative">
                <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                <input
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search chapters, theorems, gradients, PCA, SVM, attention, Bellman..."
                  className="w-full pl-10 pr-4 py-2.5 rounded-xl bg-[#080C14] border border-[#223047] focus:border-cyan-500/60 focus:outline-none text-sm text-slate-100 placeholder:text-slate-500"
                />
              </div>

              {loading && Object.keys(allTheory).length === 0 ? (
                <div className="py-12 text-center text-sm text-slate-400">
                  Loading 20-chapter mathematical reference...
                </div>
              ) : (
                <div className="space-y-6">
                  {HANDBOOK_CATEGORIES.map((group) => {
                    const visibleTabs = group.tabs.filter(matchesQuery);
                    if (visibleTabs.length === 0) return null;

                    return (
                      <section key={group.label} className="space-y-3">
                        <div className="flex items-center gap-2">
                          <span
                            className={`px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ${group.accent}`}
                          >
                            {group.label}
                          </span>
                          <div className="h-px flex-1 bg-[#1E293B]" />
                        </div>

                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                          {visibleTabs.map((tab) => {
                            const labNum = TAB_ID_TO_LAB_NUM[tab];
                            const th = allTheory[tab];
                            const isActive = tab === activeTab;
                            const isVisited = visitedSet.has(labNum);
                            const chList = challengesByLab.get(labNum) ?? [];
                            const chDone = chList.filter(
                              (c) => completedMap[c.id] !== undefined
                            ).length;

                            return (
                              <div
                                key={tab}
                                className={`rounded-xl border p-4 transition-colors flex flex-col justify-between gap-3 ${
                                  isActive
                                    ? 'bg-cyan-500/10 border-cyan-500/50'
                                    : 'bg-[#0F1623] border-[#1E293B] hover:border-[#30415C]'
                                }`}
                              >
                                <div className="space-y-2">
                                  <div className="flex items-start justify-between gap-2">
                                    <div className="flex items-center gap-2">
                                      <span className="px-2 py-0.5 rounded-md bg-[#080C14] border border-[#243248] text-[11px] font-mono text-cyan-300">
                                        {String(labNum).padStart(2, '0')}
                                      </span>
                                      <h3 className="text-sm font-semibold text-slate-100 leading-snug">
                                        {th?.title ?? tab}
                                      </h3>
                                    </div>
                                    <div className="flex items-center gap-1.5 shrink-0">
                                      {isActive && (
                                        <span className="px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-300 text-[10px] font-medium">
                                          Active
                                        </span>
                                      )}
                                      {chDone === chList.length && chList.length > 0 ? (
                                        <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px] font-medium">
                                          <CheckCircle2 className="w-3 h-3" />
                                          {chDone}/{chList.length}
                                        </span>
                                      ) : (
                                        <span className="px-1.5 py-0.5 rounded bg-[#080C14] text-slate-400 border border-[#223047] text-[10px] font-mono">
                                          {chDone}/{chList.length}
                                        </span>
                                      )}
                                    </div>
                                  </div>

                                  {th?.subtitle && (
                                    <p className="text-xs text-slate-400 leading-relaxed">
                                      {th.subtitle}
                                    </p>
                                  )}

                                  {th?.intuition?.[0] && (
                                    <p className="text-xs text-slate-300/90 line-clamp-2 leading-relaxed">
                                      {th.intuition[0]}
                                    </p>
                                  )}
                                </div>

                                <div className="flex items-center justify-between gap-2 pt-2 border-t border-[#1A2435]">
                                  <div className="flex items-center gap-2 text-[11px] text-slate-400">
                                    <span>{th?.formulations.length ?? 0} eqs</span>
                                    <span>&bull;</span>
                                    <span>{th?.experiments.length ?? 0} labs</span>
                                    {isVisited && (
                                      <>
                                        <span>&bull;</span>
                                        <span className="text-emerald-400">Visited</span>
                                      </>
                                    )}
                                  </div>

                                  <div className="flex items-center gap-1.5">
                                    <button
                                      type="button"
                                      onClick={() => {
                                        onOpenLabWithTheory(tab, 'verify');
                                        onClose();
                                      }}
                                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#080C14] hover:bg-[#172235] text-emerald-300 border border-[#243248] text-xs font-medium transition-colors"
                                      title="Jump straight to Try & Verify challenges"
                                    >
                                      <Target className="w-3 h-3" />
                                      <span>Verify</span>
                                    </button>
                                    <button
                                      type="button"
                                      onClick={() => {
                                        onOpenLabWithTheory(tab, 'lesson');
                                        onClose();
                                      }}
                                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 border border-cyan-500/40 text-xs font-medium transition-colors"
                                    >
                                      <FlaskConical className="w-3.5 h-3.5" />
                                      <span>Open Lab + Theory</span>
                                    </button>
                                  </div>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </section>
                    );
                  })}
                </div>
              )}
            </>
          ) : (
            /* Learning Paths View */
            <div className="space-y-5">
              {/* Overall Mastery Banner */}
              <div className="rounded-xl bg-[#0F1623] border border-[#1E293B] p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-xl bg-emerald-500/15 border border-emerald-500/40 flex items-center justify-center text-emerald-300 shrink-0">
                    <Award className="w-5 h-5" />
                  </div>
                  <div>
                    <div className="text-sm font-semibold text-slate-100">
                      Curated Curriculum &amp; Verified Checkpoints
                    </div>
                    <p className="text-xs text-slate-400">
                      Each chapter awards mastery as you explore the lab and verify its 2 live canvas challenges.
                    </p>
                  </div>
                </div>
                <div className="sm:text-right shrink-0">
                  <div className="text-xs font-mono text-emerald-300">
                    {totalCompletedChallenges} / {LAB_CHALLENGES.length} Challenges Verified
                  </div>
                  <div className="text-[11px] text-slate-400">
                    {visitedLabs.length} / 20 Labs Explored
                  </div>
                </div>
              </div>

              {/* 4 Curated Tracks */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {LEARNING_PATHS.map((track) => {
                  const trackChallenges = track.labIds.flatMap(
                    (id) => challengesByLab.get(id) ?? []
                  );
                  const completedChallengesInTrack = trackChallenges.filter(
                    (c) => completedMap[c.id] !== undefined
                  ).length;
                  const visitedInTrack = track.labIds.filter((id) =>
                    visitedSet.has(id)
                  ).length;

                  const totalPoints = track.labIds.length * 3;
                  const earnedPoints = visitedInTrack + completedChallengesInTrack;
                  const pct =
                    totalPoints > 0
                      ? Math.min(100, Math.round((earnedPoints / totalPoints) * 100))
                      : 0;

                  const nextIncompleteLabId =
                    track.labIds.find((id) => {
                      const chs = challengesByLab.get(id) ?? [];
                      return chs.some((c) => completedMap[c.id] === undefined);
                    }) ??
                    track.labIds.find((id) => !visitedSet.has(id)) ??
                    track.labIds[0];

                  const nextTab = (nextIncompleteLabId !== undefined ? LAB_NUM_TO_TAB_ID[nextIncompleteLabId] : undefined);
                  const buttonLabel =
                    earnedPoints === 0
                      ? 'Start Track'
                      : pct >= 100
                        ? 'Review Track'
                        : `Continue Track (Lab #${nextIncompleteLabId})`;

                  return (
                    <div
                      key={track.id}
                      className="rounded-xl bg-[#0F1623] border border-[#1E293B] hover:border-[#2F415D] p-5 flex flex-col justify-between gap-4 transition-colors"
                    >
                      <div className="space-y-3">
                        <div className="flex items-center justify-between gap-2">
                          <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-cyan-500/15 text-cyan-300 border border-cyan-500/35">
                            <Compass className="w-3 h-3" />
                            {track.badge}
                          </span>
                          <span className="inline-flex items-center gap-1 text-[11px] text-slate-400 font-mono">
                            <Clock className="w-3 h-3 text-slate-500" />
                            ~{track.estimatedMinutes} min
                          </span>
                        </div>

                        <div>
                          <h3 className="text-base font-semibold text-slate-100">
                            {track.title}
                          </h3>
                          <p className="text-xs text-slate-400 mt-1 leading-relaxed">
                            {track.description}
                          </p>
                        </div>

                        {/* Progress Bar */}
                        <div className="space-y-1.5">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="text-slate-300 font-medium">
                              {completedChallengesInTrack}/{trackChallenges.length} challenges &bull;{' '}
                              {visitedInTrack}/{track.labIds.length} labs visited
                            </span>
                            <span className="font-mono text-emerald-300 font-semibold">
                              {pct}%
                            </span>
                          </div>
                          <div className="h-2 rounded-full bg-[#080C14] border border-[#1E293B] overflow-hidden">
                            <div
                              className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all duration-300"
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>

                        {/* Ordered Chapter Pills */}
                        <div className="flex flex-wrap gap-1.5 pt-1">
                          {track.labIds.map((labId) => {
                            const tabId = LAB_NUM_TO_TAB_ID[labId];
                            const th = (tabId ? allTheory[tabId] : undefined);
                            const chs = challengesByLab.get(labId) ?? [];
                            const doneCount = chs.filter(
                              (c) => completedMap[c.id] !== undefined
                            ).length;
                            const allDone = chs.length > 0 && doneCount === chs.length;
                            const inProgress = !allDone && (visitedSet.has(labId) || doneCount > 0);
                            const isCurrent = tabId === activeTab;

                            return (
                              <button
                                key={labId}
                                type="button"
                                onClick={() => {
                                  tabId && onOpenLabWithTheory(tabId, 'verify');
                                  onClose();
                                }}
                                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] border transition-colors ${
                                  allDone
                                    ? 'bg-emerald-500/15 text-emerald-200 border-emerald-500/40 hover:bg-emerald-500/25'
                                    : inProgress
                                      ? 'bg-cyan-500/15 text-cyan-200 border-cyan-500/40 hover:bg-cyan-500/25'
                                      : 'bg-[#080C14] text-slate-300 border-[#223047] hover:border-[#364A6A]'
                                } ${isCurrent ? 'ring-1 ring-amber-400/70' : ''}`}
                                title={`${th?.title ?? `Lab ${labId}`} (${doneCount}/${chs.length} verified)`}
                              >
                                {allDone ? (
                                  <CheckCircle2 className="w-3 h-3 text-emerald-400 shrink-0" />
                                ) : (
                                  <span className="font-mono text-[10px] opacity-80">
                                    {String(labId).padStart(2, '0')}
                                  </span>
                                )}
                                <span className="truncate max-w-[140px]">
                                  {th?.title ?? tabId}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div className="pt-3 border-t border-[#1A2435] flex items-center justify-between gap-2">
                        <span className="text-[11px] text-slate-400 flex items-center gap-1">
                          <Sparkles className="w-3 h-3 text-amber-400" />
                          Opens live challenge verification
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            nextTab && onOpenLabWithTheory(nextTab, 'verify');
                            onClose();
                          }}
                          className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-200 border border-emerald-500/40 text-xs font-semibold transition-colors"
                        >
                          <Play className="w-3.5 h-3.5" />
                          <span>{buttonLabel}</span>
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
