import Workbench from "./components/Workbench";

export default function App() {
  return (
    <div className="min-h-full flex flex-col">
      <header className="border-b border-neutral-800 px-6 py-4 flex items-center justify-between">
        <div className="flex items-baseline gap-3">
          <h1 className="text-xl font-semibold tracking-tight">lut_colour_grade</h1>
          <span className="text-xs text-neutral-500 font-mono">v0.1 · classical</span>
        </div>
        <a
          href="https://github.com/"
          className="text-xs text-neutral-400 hover:text-neutral-200"
          target="_blank"
          rel="noreferrer"
        >
          source
        </a>
      </header>
      <main className="flex-1 px-6 py-8">
        <Workbench />
      </main>
      <footer className="border-t border-neutral-800 px-6 py-3 text-xs text-neutral-500">
        Reinhard LAB-space colour transfer → 33³ 3D LUT → Adobe Cube v1.0. Output works in
        DaVinci Resolve, Premiere, Final Cut, Photoshop, OBS, and most camera firmware.
      </footer>
    </div>
  );
}
