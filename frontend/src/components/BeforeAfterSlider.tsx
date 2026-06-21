import { useEffect, useRef, useState } from "react";

type Props = {
  beforeUrl: string;
  afterCanvas: HTMLCanvasElement | null;
  aspectRatio: number; // width / height
};

export default function BeforeAfterSlider({ beforeUrl, afterCanvas, aspectRatio }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const overlayRef = useRef<HTMLDivElement>(null);
  const [pct, setPct] = useState(50);
  const dragging = useRef(false);

  // Mount the WebGL canvas into the overlay so it appears above the before image.
  useEffect(() => {
    if (!afterCanvas || !overlayRef.current) return;
    afterCanvas.style.width = "100%";
    afterCanvas.style.height = "100%";
    afterCanvas.style.display = "block";
    afterCanvas.style.objectFit = "contain";
    overlayRef.current.appendChild(afterCanvas);
    return () => {
      if (afterCanvas.parentNode === overlayRef.current) {
        overlayRef.current?.removeChild(afterCanvas);
      }
    };
  }, [afterCanvas]);

  useEffect(() => {
    function move(clientX: number) {
      if (!containerRef.current) return;
      const rect = containerRef.current.getBoundingClientRect();
      const x = Math.min(Math.max(clientX - rect.left, 0), rect.width);
      setPct((x / rect.width) * 100);
    }
    function onMove(e: MouseEvent) {
      if (!dragging.current) return;
      move(e.clientX);
    }
    function onTouch(e: TouchEvent) {
      if (!dragging.current || !e.touches[0]) return;
      move(e.touches[0].clientX);
    }
    function onUp() {
      dragging.current = false;
    }
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    window.addEventListener("touchmove", onTouch);
    window.addEventListener("touchend", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      window.removeEventListener("touchmove", onTouch);
      window.removeEventListener("touchend", onUp);
    };
  }, []);

  return (
    <div
      ref={containerRef}
      className="relative w-full bg-neutral-900 rounded-lg overflow-hidden select-none"
      style={{ aspectRatio: `${aspectRatio}` }}
    >
      <img
        src={beforeUrl}
        alt="before"
        className="absolute inset-0 w-full h-full object-contain"
        draggable={false}
      />
      <div
        ref={overlayRef}
        className="absolute inset-0"
        style={{ clipPath: `inset(0 ${100 - pct}% 0 0)` }}
      />
      <div
        className="absolute top-0 bottom-0 w-px bg-white shadow-[0_0_8px_rgba(255,255,255,0.5)] cursor-ew-resize"
        style={{ left: `${pct}%` }}
        onMouseDown={() => (dragging.current = true)}
        onTouchStart={() => (dragging.current = true)}
      >
        <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 left-1/2 w-8 h-8 rounded-full bg-white text-neutral-900 flex items-center justify-center text-xs font-bold shadow-lg">
          ‹›
        </div>
      </div>
      <div className="absolute top-3 left-3 text-xs uppercase tracking-wider bg-black/50 backdrop-blur px-2 py-1 rounded">
        before
      </div>
      <div className="absolute top-3 right-3 text-xs uppercase tracking-wider bg-black/50 backdrop-blur px-2 py-1 rounded">
        after
      </div>
    </div>
  );
}
