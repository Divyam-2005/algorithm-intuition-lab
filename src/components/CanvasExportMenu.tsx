import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Camera, Check, ChevronDown, Download, Film, Square } from 'lucide-react';
import { getCanvasTheme } from '../utils/canvasTheme';

interface CanvasExportMenuProps {
  labTitle: string;
}

function slugifyTitle(title: string): string {
  return title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '') || 'lab';
}

export function findActiveLabCanvas(): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;
  const mainEl = document.querySelector('main');
  if (!mainEl) return null;

  const candidates = Array.from(mainEl.querySelectorAll('canvas')).filter(
    (c) => !c.closest('aside') && c.width > 0 && c.height > 0
  );
  if (candidates.length === 0) return null;

  let best = candidates[0]!;
  let bestArea = 0;
  for (const c of candidates) {
    const r = c.getBoundingClientRect();
    const area = r.width * r.height;
    if (area > bestArea) {
      bestArea = area;
      best = c;
    }
  }
  return best;
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

export function exportActiveCanvasPng(labTitle: string): boolean {
  const src = findActiveLabCanvas();
  if (!src) return false;

  const out = document.createElement('canvas');
  out.width = src.width;
  out.height = src.height;
  const ctx = out.getContext('2d');
  if (!ctx) return false;

  const theme = getCanvasTheme();
  ctx.fillStyle = theme.bg;
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.drawImage(src, 0, 0);

  // Subtle footer badge: "Algorithm Intuition Lab • <Lab Name>"
  const rect = src.getBoundingClientRect();
  const dprScale = rect.width > 0 ? out.width / rect.width : 1;
  ctx.save();
  ctx.scale(dprScale, dprScale);

  const cssW = rect.width > 0 ? rect.width : out.width;
  const cssH = rect.height > 0 ? rect.height : out.height;
  const badgeText = `Algorithm Intuition Lab • ${labTitle}`;

  ctx.font = '600 11px ui-sans-serif, system-ui, -apple-system, sans-serif';
  const textWidth = ctx.measureText(badgeText).width;
  const padX = 12;
  const pillW = textWidth + padX * 2 + 12;
  const pillH = 26;
  const x = 14;
  const y = Math.max(10, cssH - pillH - 12);

  if (x + pillW < cssW - 8) {
    ctx.fillStyle = theme.badgeBg;
    ctx.strokeStyle = theme.badgeBorder;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x, y, pillW, pillH, 8);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = theme.badgeAccent;
    ctx.beginPath();
    ctx.arc(x + 11, y + pillH * 0.5, 3, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = theme.badgeText;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(badgeText, x + 20, y + pillH * 0.5 + 0.5);
  }
  ctx.restore();

  const filename = `ail-${slugifyTitle(labTitle)}.png`;
  out.toBlob((blob) => {
    if (blob) {
      triggerBlobDownload(blob, filename);
    } else {
      const a = document.createElement('a');
      a.href = out.toDataURL('image/png');
      a.download = filename;
      a.click();
    }
  }, 'image/png');
  return true;
}

function pickSupportedWebmMime(): string | null {
  if (typeof MediaRecorder === 'undefined') return null;
  const candidates = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
  for (const mime of candidates) {
    if (typeof MediaRecorder.isTypeSupported !== 'function' || MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return null;
}

function formatCountdown(sec: number): string {
  const s = Math.max(0, Math.ceil(sec));
  const mm = String(Math.floor(s / 60)).padStart(2, '0');
  const ss = String(s % 60).padStart(2, '0');
  return `${mm}:${ss}`;
}

export const CanvasExportMenu: React.FC<CanvasExportMenuProps> = ({ labTitle }) => {
  const [menuOpen, setMenuOpen] = useState(false);
  const [exportedFlash, setExportedFlash] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [remainingSec, setRemainingSec] = useState(0);

  const rootRef = useRef<HTMLDivElement | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const tickIntervalRef = useRef<number | null>(null);
  const stopTimeoutRef = useRef<number | null>(null);

  const supportsVideo = useMemo(() => {
    if (typeof window === 'undefined' || typeof HTMLCanvasElement === 'undefined') return false;
    const proto = HTMLCanvasElement.prototype as HTMLCanvasElement & {
      captureStream?: (frameRate?: number) => MediaStream;
    };
    return typeof proto.captureStream === 'function' && typeof MediaRecorder !== 'undefined';
  }, []);

  const clearRecordingTimers = useCallback(() => {
    if (tickIntervalRef.current !== null) {
      window.clearInterval(tickIntervalRef.current);
      tickIntervalRef.current = null;
    }
    if (stopTimeoutRef.current !== null) {
      window.clearTimeout(stopTimeoutRef.current);
      stopTimeoutRef.current = null;
    }
  }, []);

  const stopRecording = useCallback(() => {
    clearRecordingTimers();
    const rec = recorderRef.current;
    if (rec && rec.state !== 'inactive') {
      try {
        rec.stop();
      } catch {
        // Ignore already-stopped MediaRecorder errors
      }
    }
  }, [clearRecordingTimers]);

  useEffect(() => {
    const onPointerDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    window.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  useEffect(() => {
    return () => {
      clearRecordingTimers();
      if (recorderRef.current && recorderRef.current.state !== 'inactive') {
        try {
          recorderRef.current.stop();
        } catch {
          // Ignore
        }
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
    };
  }, [clearRecordingTimers]);

  const handleExportPng = () => {
    setMenuOpen(false);
    const ok = exportActiveCanvasPng(labTitle);
    if (ok) {
      setExportedFlash(true);
      window.setTimeout(() => setExportedFlash(false), 1800);
    }
  };

  const startRecording = (durationSec: number) => {
    setMenuOpen(false);
    if (!supportsVideo || isRecording) return;

    const canvas = findActiveLabCanvas() as
      | (HTMLCanvasElement & { captureStream?: (fps?: number) => MediaStream })
      | null;
    if (!canvas || typeof canvas.captureStream !== 'function') return;

    const mimeType = pickSupportedWebmMime();
    try {
      const stream = canvas.captureStream(60);
      streamRef.current = stream;
      chunksRef.current = [];

      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);
      recorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          chunksRef.current.push(ev.data);
        }
      };

      recorder.onstop = () => {
        clearRecordingTimers();
        setIsRecording(false);
        setRemainingSec(0);
        if (streamRef.current) {
          streamRef.current.getTracks().forEach((t) => t.stop());
          streamRef.current = null;
        }
        if (chunksRef.current.length > 0) {
          const blob = new Blob(chunksRef.current, { type: mimeType ?? 'video/webm' });
          triggerBlobDownload(blob, `ail-${slugifyTitle(labTitle)}-${durationSec}s.webm`);
          setExportedFlash(true);
          window.setTimeout(() => setExportedFlash(false), 1800);
        }
        chunksRef.current = [];
        recorderRef.current = null;
      };

      recorder.start(250);
      setIsRecording(true);
      setRemainingSec(durationSec);

      const endAt = performance.now() + durationSec * 1000;
      tickIntervalRef.current = window.setInterval(() => {
        const left = Math.max(0, Math.ceil((endAt - performance.now()) / 1000));
        setRemainingSec(left);
      }, 200);

      stopTimeoutRef.current = window.setTimeout(() => {
        stopRecording();
      }, durationSec * 1000);
    } catch {
      clearRecordingTimers();
      setIsRecording(false);
      setRemainingSec(0);
    }
  };

  return (
    <div ref={rootRef} className="relative flex items-center">
      {isRecording ? (
        <div className="inline-flex items-center gap-2 px-2.5 py-1 rounded-lg bg-rose-500/20 border border-rose-500/50 text-xs font-mono text-rose-200">
          <span className="w-2 h-2 rounded-full bg-rose-500 animate-pulse" />
          <span className="font-semibold tabular-nums">REC {formatCountdown(remainingSec)}</span>
          <button
            type="button"
            onClick={stopRecording}
            className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-rose-500/30 hover:bg-rose-500/45 text-[11px] font-sans font-medium text-rose-100 transition-colors"
            title="Stop recording and save .webm"
          >
            <Square className="w-2.5 h-2.5 fill-current" />
            <span>Stop</span>
          </button>
        </div>
      ) : (
        <button
          type="button"
          onClick={() => setMenuOpen((o) => !o)}
          className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
            exportedFlash
              ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
              : 'bg-[#090D16] hover:bg-[#151E2E] text-slate-200 border-[#263246]'
          }`}
          title="Export high-res PNG or record WebM animation clip"
        >
          {exportedFlash ? (
            <>
              <Check className="w-3.5 h-3.5 text-emerald-400" />
              <span className="hidden sm:inline">Saved</span>
            </>
          ) : (
            <>
              <Download className="w-3.5 h-3.5 text-cyan-400" />
              <span className="hidden sm:inline">Export</span>
              <ChevronDown
                className={`w-3 h-3 text-slate-400 transition-transform ${
                  menuOpen ? 'rotate-180' : ''
                }`}
              />
            </>
          )}
        </button>
      )}

      {menuOpen && !isRecording && (
        <div className="absolute right-0 top-full mt-1.5 w-60 rounded-xl bg-[#111827] border border-[#263246] shadow-2xl p-1.5 z-50 space-y-1">
          <button
            type="button"
            onClick={handleExportPng}
            className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-left text-xs text-slate-200 hover:bg-[#192338] transition-colors"
          >
            <Camera className="w-4 h-4 text-cyan-400 shrink-0" />
            <div>
              <div className="font-medium">Export High-Res PNG</div>
              <div className="text-[10px] text-slate-400">Snapshot with lab footer badge</div>
            </div>
          </button>

          <div className="h-px bg-[#1F2937] my-1" />

          {supportsVideo ? (
            <>
              <button
                type="button"
                onClick={() => startRecording(5)}
                className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-left text-xs text-slate-200 hover:bg-[#192338] transition-colors"
              >
                <Film className="w-4 h-4 text-rose-400 shrink-0" />
                <div>
                  <div className="font-medium">Record 5s Clip (.webm)</div>
                  <div className="text-[10px] text-slate-400">60 FPS native canvas stream</div>
                </div>
              </button>
              <button
                type="button"
                onClick={() => startRecording(10)}
                className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-left text-xs text-slate-200 hover:bg-[#192338] transition-colors"
              >
                <Film className="w-4 h-4 text-amber-400 shrink-0" />
                <div>
                  <div className="font-medium">Record 10s Clip (.webm)</div>
                  <div className="text-[10px] text-slate-400">60 FPS extended lecture loop</div>
                </div>
              </button>
            </>
          ) : (
            <div className="px-2.5 py-2 text-[11px] text-slate-400">
              WebM video recording is unavailable in this browser.
            </div>
          )}
        </div>
      )}
    </div>
  );
};
