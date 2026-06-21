import { useCallback, useRef, useState } from "react";

type Props = {
  label: string;
  file: File | null;
  previewUrl: string | null;
  onFile: (file: File) => void;
};

export default function DropZone({ label, file, previewUrl, onFile }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = useCallback(
    (files: FileList | null) => {
      if (!files || files.length === 0) return;
      const f = files[0];
      if (!f.type.startsWith("image/")) return;
      onFile(f);
    },
    [onFile],
  );

  return (
    <div
      className={[
        "relative rounded-lg border-2 border-dashed transition-colors aspect-[4/3] overflow-hidden",
        dragging
          ? "border-emerald-400 bg-emerald-500/5"
          : "border-neutral-700 hover:border-neutral-500 bg-neutral-900",
      ].join(" ")}
      onClick={() => inputRef.current?.click()}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        handleFiles(e.dataTransfer.files);
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => handleFiles(e.target.files)}
      />
      {previewUrl ? (
        <img
          src={previewUrl}
          alt={label}
          className="absolute inset-0 w-full h-full object-cover"
        />
      ) : (
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center px-4">
          <div className="text-2xl font-medium text-neutral-300">{label}</div>
          <div className="text-xs text-neutral-500 mt-2">click or drop an image</div>
        </div>
      )}
      {file && (
        <div className="absolute bottom-0 left-0 right-0 bg-black/60 text-xs px-3 py-1.5 text-neutral-300 truncate">
          {file.name}
        </div>
      )}
    </div>
  );
}
