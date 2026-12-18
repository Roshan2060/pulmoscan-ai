import { ScanLine } from "lucide-react";

export default function Navbar() {
  return (
    <nav className="border-b border-slate-200 bg-white">
      <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">

        <div className="flex items-center gap-3">
          <div className="bg-teal-600 text-white p-2.5 rounded-xl">
            <ScanLine size={26} />
          </div>

          <div>
            <h1 className="text-xl font-bold text-slate-900">
              PulmoScan AI
            </h1>

            <p className="text-xs text-slate-500">
              Chest X-ray classification
            </p>
          </div>
        </div>

        <span className="text-sm font-medium text-slate-500">
          Model V2.0
        </span>

      </div>
    </nav>
  );
}