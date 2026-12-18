import { useEffect, useRef, useState } from "react";
import { UploadCloud, X, ImageIcon } from "lucide-react";

export default function ImageUpload({ file, onFileChange }) {
  const inputRef = useRef(null);

  const preview = useRef(null);
  const [error, setError] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  const MAX_SIZE = 5 * 1024 * 1024;

  // Create and clean up the image preview
  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    preview.current.src = url;
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // Validate the selected image
  function handleFile(selectedFile) {
    if (!selectedFile) return;

    setError("");

    const allowedTypes = ["image/jpeg", "image/png"];

    if (!allowedTypes.includes(selectedFile.type)) {
      setError("Only JPEG and PNG images are supported.");
      return;
    }

    if (selectedFile.size > MAX_SIZE) {
      setError("Image size must not exceed 5 MB.");
      return;
    }

    onFileChange(selectedFile);
  }

  // Handle input selection
  function handleChange(event) {
    handleFile(event.target.files[0]);
    event.target.value = "";
  }

  // Handle drag and drop
  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);

    handleFile(event.dataTransfer.files[0]);
  }

  // Remove the selected image
  function removeImage() {
    onFileChange(null);
    setError("");

    if (inputRef.current) {
      inputRef.current.value = "";
    }
  }

  return (
    <div className="space-y-4">

      <input
        ref={inputRef}
        type="file"
        accept="image/jpeg,image/png"
        onChange={handleChange}
        className="hidden"
      />

      {!file ? (
        <button
          type="button"
          onClick={() => inputRef.current.click()}
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className={`w-full min-h-80 border-2 border-dashed
          rounded-xl flex flex-col items-center justify-center
          p-6 cursor-pointer transition-colors
          ${
            isDragging
              ? "border-teal-600 bg-teal-50"
              : "border-slate-300 hover:border-teal-500 hover:bg-slate-50"
          }`}
        >
          <div className="bg-teal-50 text-teal-600 p-4 rounded-full">
            <UploadCloud size={38} />
          </div>

          <span className="mt-5 font-semibold text-slate-700">
            Click to upload or drag and drop
          </span>

          <span className="text-sm text-slate-500 mt-2">
            JPEG or PNG, up to 5 MB and 16 megapixels
          </span>

          <span className="mt-5 bg-teal-600 text-white px-5 py-2.5 rounded-lg">
            Browse Files
          </span>
        </button>
      ) : (
        <div className="relative rounded-xl overflow-hidden bg-slate-950">


            <img
              ref={preview}
              alt="Uploaded chest X-ray"
              className="w-full h-80 object-contain"
            />

          <button
            onClick={removeImage}
            type="button"
            aria-label="Remove image"
            className="absolute top-3 right-3 p-2
            bg-white/90 text-slate-800 rounded-full
            hover:bg-red-500 hover:text-white transition"
          >
            <X size={20} />
          </button>

        </div>
      )}

      {file && (
        <div className="flex items-center gap-3 bg-slate-50 p-4 rounded-xl">

          <ImageIcon className="text-teal-600 shrink-0" />

          <div className="min-w-0">
            <p className="text-sm font-medium truncate">
              {file.name}
            </p>

            <p className="text-xs text-slate-500">
              {(file.size / 1024).toFixed(1)} KB
            </p>
          </div>

        </div>
      )}

      {error && (
        <p role="alert" className="text-sm text-red-600 bg-red-50 p-3 rounded-lg">
          {error}
        </p>
      )}

    </div>
  );
}
