import {
  ScanLine,
  CircleCheck,
  TriangleAlert,
  LoaderCircle,
} from "lucide-react";

export default function PredictionResult({
  result,
  loading,
  error,
}) {
  if (loading) {
    return (
      <div className="min-h-80 flex flex-col items-center justify-center">
        <LoaderCircle
          size={45}
          className="animate-spin text-teal-600"
        />

        <h3 className="mt-5 font-semibold text-slate-700">
          Analyzing X-ray
        </h3>

        <p className="text-sm text-slate-500 mt-2">
          Running CNN inference...
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div
        role="alert"
        className="bg-red-50 border border-red-200 rounded-xl p-5"
      >
        <TriangleAlert className="text-red-600 mb-3" />

        <h3 className="font-semibold text-red-700">
          Analysis failed
        </h3>

        <p className="text-sm text-red-600 mt-2">
          {error}
        </p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="min-h-80 flex flex-col items-center justify-center text-slate-400">

        <ScanLine size={52} strokeWidth={1.2} />

        <p className="mt-4 font-medium text-slate-500">
          No analysis yet
        </p>

        <p className="text-sm mt-2 text-center">
          Upload a chest X-ray and start analysis.
        </p>

      </div>
    );
  }

  const isPneumonia = result.prediction === "PNEUMONIA";

  const score = Number(result.pneumonia_score);

  return (
    <div className="space-y-5">

      {/* Prediction label */}

      <div
        className={`rounded-xl border p-5 ${
          isPneumonia
            ? "bg-amber-50 border-amber-200"
            : "bg-teal-50 border-teal-200"
        }`}
      >
        <div className="flex items-center gap-3">

          {isPneumonia ? (
            <TriangleAlert
              size={30}
              className="text-amber-600"
            />
          ) : (
            <CircleCheck
              size={30}
              className="text-teal-600"
            />
          )}

          <div>
            <p className="text-sm text-slate-500">
              Predicted class
            </p>

            <h3
              className={`text-2xl font-bold ${
                isPneumonia
                  ? "text-amber-700"
                  : "text-teal-700"
              }`}
            >
              {result.prediction}
            </h3>
          </div>

        </div>
      </div>

      {/* Model score */}

      <div className="border border-slate-200 p-5 rounded-xl">

        <div className="flex items-center justify-between">

          <p className="text-sm font-medium text-slate-600">
            Pneumonia model score
          </p>

          <p className="text-xl font-bold">
            {score.toFixed(4)}
          </p>

        </div>

        <div className="h-3 bg-slate-100 rounded-full relative mt-4">

          <div
            className="h-full bg-teal-600 rounded-full"
            style={{ width: `${score * 100}%` }}
          />

          <div
            className="absolute top-0 h-3 w-0.5 bg-slate-900"
            style={{ left: `${result.threshold * 100}%` }}
          />

        </div>

        <div className="flex justify-between mt-2 text-xs text-slate-500">
          <span>0.0</span>
          <span>1.0</span>
        </div>

        <p className="text-xs text-slate-500 mt-3">
          Classification threshold:{" "}
          {Number(result.threshold).toFixed(4)}
        </p>

      </div>

      {/* Model information */}

      <div className="bg-slate-50 rounded-xl p-4 space-y-3 text-sm">

        <div className="flex justify-between">
          <span className="text-slate-500">
            Model version
          </span>

          <span className="font-medium">
            {result.model_version}
          </span>
        </div>

        <div className="flex justify-between">
          <span className="text-slate-500">
            Architecture
          </span>

          <span className="font-medium">
            Custom CNN
          </span>
        </div>

        <div className="flex justify-between">
          <span className="text-slate-500">
            Input dimensions
          </span>

          <span className="font-medium">
            224 × 224 × 1
          </span>
        </div>

      </div>

      <div className="bg-amber-50 border border-amber-200 rounded-xl p-4">

        <p className="text-xs text-amber-800">
          {result.disclaimer}
          {" "}The model score is not a clinically validated
          probability of disease.
        </p>

      </div>

    </div>
  );
}