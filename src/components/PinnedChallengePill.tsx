import React, { useEffect, useMemo } from 'react';
import { CheckCircle2, Maximize2, PinOff, Target } from 'lucide-react';
import {
  markChallengeCompleted,
  useCompletedChallenges,
  useLabMetrics,
} from '../challenges/challengeBus';
import { LAB_CHALLENGES } from '../challenges/challengesData';
import { TAB_ID_TO_LAB_NUM } from '../challenges/types';
import type { TabId } from '../utils/urlState';

interface PinnedChallengePillProps {
  activeTab: TabId;
  visible: boolean;
  onOpenVerify: () => void;
  onUnpin: () => void;
}

export const PinnedChallengePill: React.FC<PinnedChallengePillProps> = ({
  activeTab,
  visible,
  onOpenVerify,
  onUnpin,
}) => {
  const labId = TAB_ID_TO_LAB_NUM[activeTab];
  const metrics = useLabMetrics(labId);
  const completedMap = useCompletedChallenges();

  const labChallenges = useMemo(
    () => LAB_CHALLENGES.filter((c) => c.labId === labId),
    [labId]
  );

  const evaluations = useMemo(
    () =>
      labChallenges.map((ch) => ({
        challenge: ch,
        res: ch.evaluate(metrics),
      })),
    [labChallenges, metrics]
  );

  useEffect(() => {
    for (const { challenge, res } of evaluations) {
      if (res.passed && completedMap[challenge.id] === undefined) {
        markChallengeCompleted(challenge.id);
      }
    }
  }, [evaluations, completedMap]);

  if (!visible || labChallenges.length === 0) return null;

  const doneCount = evaluations.filter(
    (e) => e.res.passed || completedMap[e.challenge.id] !== undefined
  ).length;

  // Focus on first incomplete challenge, or first challenge if all done
  const activeEval =
    evaluations.find((e) => !e.res.passed && completedMap[e.challenge.id] === undefined) ??
    evaluations[0]!;

  return (
    <div className="absolute bottom-14 md:bottom-3 left-3 z-20 max-w-[310px] rounded-xl bg-[#111827]/90 backdrop-blur-md border border-[#263246] shadow-2xl p-2.5 space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={onOpenVerify}
          className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-cyan-300 hover:text-cyan-200 truncate"
        >
          <Target className="w-3.5 h-3.5 text-amber-400 shrink-0" />
          <span className="truncate">
            Challenge ({doneCount}/{labChallenges.length})
          </span>
        </button>

        <div className="flex items-center gap-1 shrink-0">
          <button
            type="button"
            onClick={onOpenVerify}
            className="p-1 rounded hover:bg-[#1E293B] text-slate-400 hover:text-cyan-300"
            title="Expand Challenge Drawer"
          >
            <Maximize2 className="w-3 h-3" />
          </button>
          <button
            type="button"
            onClick={onUnpin}
            className="p-1 rounded hover:bg-[#1E293B] text-slate-400 hover:text-rose-300"
            title="Unpin Tracker"
          >
            <PinOff className="w-3 h-3" />
          </button>
        </div>
      </div>

      <div className="text-[11px] text-slate-200 font-medium truncate flex items-center gap-1.5">
        {(activeEval.res.passed || completedMap[activeEval.challenge.id] !== undefined) && (
          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
        )}
        <span className="truncate">{activeEval.challenge.title}</span>
      </div>

      <div className="w-full h-1.5 rounded-full bg-[#090D16] overflow-hidden">
        <div
          className={`h-full transition-all duration-200 ${
            activeEval.res.passed ? 'bg-emerald-400' : 'bg-cyan-400'
          }`}
          style={{ width: `${activeEval.res.progress}%` }}
        />
      </div>

      <div className="flex items-center justify-between gap-2 font-mono text-[10px] tabular-nums">
        <span className="text-slate-400 truncate">{activeEval.res.currentReadout}</span>
        <span className="text-amber-300 shrink-0">{activeEval.res.progress}%</span>
      </div>
    </div>
  );
};
