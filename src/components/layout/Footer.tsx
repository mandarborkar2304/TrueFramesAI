export function Footer() {
  return (
    <footer className="border-t border-[#e8eaed] bg-[#f8f9fa]">
      <div className="mx-auto flex max-w-5xl flex-col items-start justify-between gap-2 px-4 py-5 text-xs text-[#5f6368] sm:flex-row sm:items-center sm:px-6">
        <span>TrueFrame — Tri-Stream PyTorch & Signal-Level Image Forensics</span>
        <a
          href="https://github.com/mandarborkar2304/TrueFramesAI"
          target="_blank"
          rel="noreferrer"
          className="text-[#1a73e8] hover:underline"
        >
          Source & Architecture Docs
        </a>
      </div>
    </footer>
  );
}
