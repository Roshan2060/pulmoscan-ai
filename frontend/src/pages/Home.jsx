import { useState } from "react";
import { ScanLine, LoaderCircle } from "lucide-react";

import ImageUpload from "../components/ImageUpload";
import PredictionResult from "../components/PredictionResult";
import { predictImage } from "../services/api";

export default function Home() {

  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function handleFileChange(selectedFile) {

    if (loading) return;

    setFile(selectedFile);
    setResult(null);
    setError("");
  }

  async function handlePredict() {

    if (!file || loading) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {

      const data = await predictImage(file);

      setResult(data);

    } catch (err) {

      const detail = err.response?.data?.detail;

      setError(
        typeof detail === "string"
          ? detail
          : "Unable to analyze the image. Please try again."
      );

    } finally {

      setLoading(false);
    }
  }

  return (
    <main className="max-w-7xl mx-auto px-6 py-12">

      {/* Heading */}

      <section className="text-center max-w-3xl mx-auto">

        <h1 className="text-4xl md:text-5xl font-bold tracking-tight">
          AI-powered chest X-ray
          <span className="text-teal-600"> analysis</span>
        </h1>

        <p className="mt-5 text-slate-500 text-lg leading-relaxed">
          Upload a chest X-ray image to explore pneumonia
          classification using our trained convolutional
          neural network. Use only de-identified images without patient details.
        </p>

      </section>

      <section className="grid grid-cols-1 md:grid-cols-2 gap-6 mt-12">

        {/* Image upload */}

        <div className="bg-white rounded-2xl border border-slate-200 p-6">

          <h2 className="text-xl font-semibold mb-5">
            Upload X-ray
          </h2>

          <fieldset disabled={loading}>

            <ImageUpload
              file={file}
              onFileChange={handleFileChange}
            />

          </fieldset>

          <button
            onClick={handlePredict}
            disabled={!file || loading}
            className="w-full mt-5 bg-teal-600 hover:bg-teal-700
            text-white py-3 rounded-xl font-semibold
            flex items-center justify-center gap-2
            disabled:bg-slate-300
            disabled:cursor-not-allowed transition"
          >

            {loading ? (
              <>
                <LoaderCircle
                  size={20}
                  className="animate-spin"
                />
                Analyzing...
              </>
            ) : (
              <>
                <ScanLine size={20} />
                Analyze X-ray
              </>
            )}

          </button>

        </div>

        {/* Prediction result */}

        <div className="bg-white rounded-2xl border border-slate-200 p-6">

          <h2 className="text-xl font-semibold mb-5">
            Analysis Result
          </h2>

          <PredictionResult
            result={result}
            loading={loading}
            error={error}
          />

        </div>

      </section>

      <p className="text-center text-sm text-slate-500 mt-8">
        Educational prototype. Not intended for medical diagnosis.
      </p>

    </main>
  );
}