import React, { useState } from 'react';
import { ChevronDown, HelpCircle } from 'lucide-react';

interface IntuitionCardProps {
  bullets: [string, string, string];
  defaultOpen?: boolean;
}

export const IntuitionCard: React.FC<IntuitionCardProps> = ({
  bullets,
  defaultOpen = false,
}) => {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className="border-b border-[#1F2937] bg-[#0D1320]">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="w-full px-3.5 py-2 flex items-center justify-between text-xs font-medium text-cyan-300 hover:bg-[#131C2E] transition-colors"
      >
        <span className="inline-flex items-center gap-1.5">
          <HelpCircle className="w-3.5 h-3.5 text-cyan-400" />
          What am I looking at?
        </span>
        <ChevronDown
          className={`w-3.5 h-3.5 text-slate-400 transition-transform ${
            open ? 'rotate-180' : ''
          }`}
        />
      </button>
      {open && (
        <ul className="px-3.5 pb-3 pt-1 space-y-1.5 text-[11px] text-slate-300 leading-relaxed">
          {bullets.map((b, i) => (
            <li key={i} className="flex items-start gap-2">
              <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 mt-1.5 shrink-0" />
              <span>{b}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
};
