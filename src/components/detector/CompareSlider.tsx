import React, { useCallback, useRef, useState } from 'react';

type CompareSliderProps = {
  leftUrl: string;
  rightUrl: string;
  leftLabel: string;
  rightLabel: string;
};

export function CompareSlider({ leftUrl, rightUrl, leftLabel, rightLabel }: CompareSliderProps) {
  const [position, setPosition] = useState(50);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const updateFromClientX = useCallback((clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(1, rect.width)) * 100;
    setPosition(Math.min(100, Math.max(0, pct)));
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    updateFromClientX(e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  return (
    <div
      ref={containerRef}
      role="slider"
      tabIndex={0}
      aria-label="Image forensic comparison slider"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(position)}
      onKeyDown={(e) => {
        if (e.key === 'ArrowLeft') setPosition((p) => Math.max(0, p - 4));
        if (e.key === 'ArrowRight') setPosition((p) => Math.min(100, p + 4));
      }}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      className="relative h-80 w-full cursor-ew-resize select-none overflow-hidden rounded border border-[#e8eaed] bg-[#0f172a] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1a73e8]"
    >
      {/* Right / Underlay layer */}
      <img
        src={rightUrl}
        alt={rightLabel}
        draggable={false}
        className="pointer-events-none h-full w-full object-contain"
      />

      {/* Left / Clipped Overlay layer */}
      <div
        className="pointer-events-none absolute inset-0 bg-[#f8f9fa]"
        style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
      >
        <img
          src={leftUrl}
          alt={leftLabel}
          draggable={false}
          className="h-full w-full object-contain"
        />
      </div>

      {/* Labels */}
      <span className="pointer-events-none absolute left-2.5 top-2.5 rounded bg-white/90 px-2 py-0.5 text-[11px] font-medium text-[#202124] shadow-sm">
        {leftLabel}
      </span>
      <span className="pointer-events-none absolute right-2.5 top-2.5 rounded bg-[#202124]/85 px-2 py-0.5 text-[11px] font-medium text-white shadow-sm">
        {rightLabel}
      </span>

      {/* Divider handle */}
      <div
        className="pointer-events-none absolute inset-y-0 w-0.5 bg-white shadow"
        style={{ left: `${position}%` }}
      >
        <div className="absolute left-1/2 top-1/2 flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-[#dadce0] bg-white text-[10px] font-bold text-[#1a73e8] shadow-md transition-transform">
          ↔
        </div>
      </div>
    </div>
  );
}
