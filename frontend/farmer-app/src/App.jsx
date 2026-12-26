
import { useEffect, useRef, useState } from "react";

const API_URL = "http://127.0.0.1:8000/api/v1/predict";
const MAX_FILE_SIZE = 10 * 1024 * 1024;

function App() {
  const fileInputRef = useRef(null);

  const [selectedImage, setSelectedImage] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [error, setError] = useState("");
  const [analysing, setAnalysing] = useState(false);
  const [result, setResult] = useState(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleImage = (file) => {
    setError("");

    if (!file) return;

    if (!["image/jpeg", "image/png"].includes(file.type)) {
      setError("Please select a valid JPG or PNG image.");
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      setError("Image is too large. Maximum allowed size is 10 MB.");
      return;
    }

    setSelectedImage(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
  };

  const removeImage = () => {
    setSelectedImage(null);
    setPreviewUrl(null);
    setResult(null);
    setError("");
    setAnalysing(false);

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const analyseImage = async () => {
    if (!selectedImage || analysing) return;

    setAnalysing(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedImage);

      const response = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Prediction failed. Please try again."
        );
      }

      if (!data.success || !data.prediction) {
        throw new Error("Unexpected response from prediction server.");
      }

      setResult(data.prediction);

    } catch (err) {
      setError(
        err.message.includes("Failed to fetch")
          ? "Cannot connect to the AI server. Make sure FastAPI is running."
          : err.message
      );
    } finally {
      setAnalysing(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#f8faf8] text-gray-800">

      {/* Navigation */}
      <nav className="flex items-center justify-between px-6 md:px-16 py-5 bg-white border-b border-gray-100">

        <div className="flex items-center gap-2">
          <span className="text-3xl">🌱</span>
          <span className="text-xl font-bold text-green-800">
            PlantDiseaseAI
          </span>
        </div>

        <div className="hidden md:flex items-center gap-8 text-sm font-medium">
          <a href="#home" className="hover:text-green-700">Home</a>
          <a href="#features" className="hover:text-green-700">Features</a>
          <a href="#how-it-works" className="hover:text-green-700">
            How it works
          </a>
        </div>

        <a
          href="#detect"
          className="bg-green-700 text-white px-5 py-2.5 rounded-lg text-sm font-semibold hover:bg-green-800 transition"
        >
          Detect Disease
        </a>
      </nav>

      <main id="home">

        {/* Hero Section */}
        <section className="max-w-7xl mx-auto px-6 md:px-16 py-20 md:py-28 grid md:grid-cols-2 gap-14 items-center">

          <div>
            <span className="inline-block bg-green-100 text-green-800 px-4 py-2 rounded-full text-sm font-semibold mb-6">
              AI-powered Plant Health Platform
            </span>

            <h1 className="text-4xl md:text-6xl font-bold leading-tight text-gray-900">
              Protect Your Crops with{" "}
              <span className="text-green-700">
                Artificial Intelligence
              </span>
            </h1>

            <p className="mt-6 text-gray-600 text-lg leading-relaxed">
              Identify plant diseases using AI-powered image analysis.
              Get insights to help you understand crop problems and
              make better-informed decisions.
            </p>

            <div className="flex flex-wrap gap-4 mt-9">
              <a
                href="#detect"
                className="bg-green-700 text-white px-7 py-3.5 rounded-lg font-semibold hover:bg-green-800 transition"
              >
                Analyze a Plant Image →
              </a>

              <a
                href="#how-it-works"
                className="border border-gray-300 px-7 py-3.5 rounded-lg font-semibold hover:bg-gray-100 transition"
              >
                Learn More
              </a>
            </div>

            <div className="flex flex-wrap gap-6 mt-10 text-sm text-gray-500">
              <span>✓ AI-based detection</span>
              <span>✓ Multiple crops</span>
              <span>✓ Feedback-driven learning</span>
            </div>
          </div>

          <div className="relative">
            <img
              src="https://images.unsplash.com/photo-1500382017468-9049fed747ef?w=1200"
              alt="Agricultural field"
              className="w-full h-[420px] object-cover rounded-3xl shadow-xl"
            />

            <div className="absolute bottom-5 left-5 right-5 bg-white/95 backdrop-blur rounded-xl p-4 shadow-lg">
              <p className="text-sm font-semibold text-green-800">
                Smarter Agriculture
              </p>
              <p className="text-xs text-gray-600 mt-1">
                Supporting better crop-health decisions through AI.
              </p>
            </div>
          </div>

        </section>

        {/* Disease Detection */}
        <section id="detect" className="bg-green-50 py-20 px-6">

          <div className="max-w-3xl mx-auto text-center">

            <span className="text-green-700 font-semibold text-sm uppercase tracking-wider">
              Disease Detection
            </span>

            <h2 className="text-3xl md:text-4xl font-bold mt-3 text-gray-900">
              Analyze Your Plant
            </h2>

            <p className="text-gray-600 mt-4">
              Upload a clear image of a plant leaf to get started.
            </p>

            {/* Upload Area */}
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                handleImage(e.dataTransfer.files[0]);
              }}
              className="mt-10 bg-white border-2 border-dashed border-green-300 rounded-2xl p-8 md:p-12 hover:border-green-600 transition"
            >

              {previewUrl ? (
                <div className="space-y-5">

                  <img
                    src={previewUrl}
                    alt="Selected plant"
                    className="max-h-80 max-w-full mx-auto rounded-xl object-contain"
                  />

                  <div>
                    <p className="font-semibold text-gray-800 break-all">
                      {selectedImage.name}
                    </p>
                    <p className="text-sm text-gray-500 mt-1">
                      {(selectedImage.size / (1024 * 1024)).toFixed(2)} MB
                    </p>
                  </div>

                  <div className="flex flex-wrap justify-center gap-3">

                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      disabled={analysing}
                      className="border border-green-700 text-green-700 px-5 py-2.5 rounded-lg font-semibold hover:bg-green-50 disabled:opacity-50"
                    >
                      Replace Image
                    </button>

                    <button
                      type="button"
                      onClick={removeImage}
                      disabled={analysing}
                      className="border border-red-300 text-red-600 px-5 py-2.5 rounded-lg font-semibold hover:bg-red-50 disabled:opacity-50"
                    >
                      Remove Image
                    </button>

                  </div>
                </div>
              ) : (
                <div>
                  <div className="text-5xl mb-4">📷</div>

                  <h3 className="text-xl font-semibold text-gray-800">
                    Upload a plant image
                  </h3>

                  <p className="text-gray-500 text-sm mt-2">
                    Drag and drop an image here or click to browse
                  </p>

                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="mt-6 bg-green-700 text-white px-7 py-3 rounded-lg font-semibold hover:bg-green-800 transition"
                  >
                    Select Image
                  </button>
                </div>
              )}

              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png"
                className="hidden"
                onChange={(e) => {
                  handleImage(e.target.files[0]);
                  e.target.value = "";
                }}
              />

              <p className="text-xs text-gray-400 mt-5">
                Supported formats: JPG and PNG · Maximum size: 10 MB
              </p>

              {error && (
                <div
                  role="alert"
                  className="mt-5 bg-red-50 border border-red-200 text-red-600 text-sm font-medium rounded-lg p-3"
                >
                  {error}
                </div>
              )}

              {selectedImage && (
                <button
                  type="button"
                  onClick={analyseImage}
                  disabled={analysing}
                  className="mt-7 w-full md:w-auto bg-green-700 text-white px-9 py-3.5 rounded-lg font-semibold hover:bg-green-800 transition disabled:opacity-60"
                >
                  {analysing ? "Analyzing plant..." : "Analyse Image →"}
                </button>
              )}

            </div>

            {/* Loading Indicator */}
            {analysing && (
              <div className="mt-8 bg-white rounded-xl p-6 shadow-sm">
                <div className="animate-spin rounded-full h-9 w-9 border-4 border-green-200 border-t-green-700 mx-auto" />
                <p className="mt-4 font-semibold text-gray-800">
                  Analyzing your plant image
                </p>
                <p className="text-sm text-gray-500 mt-2">
                  Our ResNet50 model is processing your image.
                </p>
              </div>
            )}

            {/* Prediction Results */}
            {result && (
              <div className="mt-10 bg-white border border-green-200 rounded-2xl p-6 md:p-8 shadow-sm text-left">

                <div className="flex items-center justify-between gap-3 mb-6">
                  <div>
                    <span className="text-xs font-semibold uppercase tracking-wider text-green-700">
                      AI Analysis Result
                    </span>
                    <h3 className="text-2xl font-bold text-gray-900 mt-1">
                      Prediction Complete
                    </h3>
                  </div>
                  <span className="text-3xl">🌿</span>
                </div>

                <div className="bg-green-50 rounded-xl p-5">
                  <p className="text-sm text-green-800 font-medium">
                    Detected Crop
                  </p>
                  <h4 className="text-2xl font-bold text-gray-900 mt-1">
                    {result.crop}
                  </h4>

                  <p className="text-sm text-green-800 font-medium mt-5">
                    Predicted Disease
                  </p>
                  <h4 className="text-xl font-bold text-gray-900 mt-1">
                    {result.disease}
                  </h4>

                  <div className="mt-6">
                    <div className="flex justify-between text-sm mb-2">
                      <span className="text-gray-600">
                        Model confidence score
                      </span>
                      <strong className="text-green-800">
                        {result.confidence.toFixed(2)}%
                      </strong>
                    </div>

                    <div className="w-full bg-green-100 rounded-full h-3">
                      <div
                        className="bg-green-600 h-3 rounded-full transition-all"
                        style={{ width: `${result.confidence}%` }}
                      />
                    </div>
                  </div>
                </div>

                <div className="mt-7">
                  <h4 className="font-bold text-gray-900">
                    Top 5 predictions
                  </h4>

                  <div className="mt-4 space-y-4">
                    {result.top_predictions.map((item, index) => (
                      <div key={item.class_name}>
                        <div className="flex justify-between gap-3 text-sm mb-1">
                          <span className="text-gray-700 break-all">
                            {index + 1}. {item.class_name.replaceAll("__", " · ").replaceAll("_", " ")}
                          </span>
                          <strong className="text-gray-800 whitespace-nowrap">
                            {item.confidence.toFixed(2)}%
                          </strong>
                        </div>

                        <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
                          <div
                            className="h-full bg-green-600 rounded-full"
                            style={{ width: `${item.confidence}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <p className="text-xs text-gray-500 mt-7">
                  Model version: {result.model_version}
                </p>

                <div className="mt-5 bg-amber-50 border border-amber-200 rounded-lg p-4 text-sm text-amber-900">
                  This is an AI-generated prediction, not a confirmed
                  agricultural diagnosis. Verify uncertain results before
                  making treatment decisions.
                </div>

                <button
                  type="button"
                  onClick={removeImage}
                  className="mt-6 w-full bg-green-700 text-white py-3 rounded-lg font-semibold hover:bg-green-800 transition"
                >
                  Analyse Another Image
                </button>

              </div>
            )}

          </div>
        </section>

        {/* Features */}
        <section id="features" className="max-w-7xl mx-auto px-6 md:px-16 py-20">

          <div className="text-center mb-12">
            <span className="text-green-700 font-semibold text-sm">
              OUR CAPABILITIES
            </span>
            <h2 className="text-3xl font-bold mt-3">
              Smarter Tools for Healthier Crops
            </h2>
          </div>

          <div className="grid md:grid-cols-3 gap-7">
            {[
              {
                icon: "🔬",
                title: "AI Disease Detection",
                description:
                  "Analyze plant images using deep learning to identify potential diseases.",
              },
              {
                icon: "🌿",
                title: "Treatment Insights",
                description:
                  "Understand potential treatment options and crop-care recommendations.",
              },
              {
                icon: "🧠",
                title: "Learning by Feedback",
                description:
                  "Collect and verify feedback to help improve future model versions.",
              },
            ].map((feature) => (
              <div
                key={feature.title}
                className="bg-white p-8 rounded-2xl border border-gray-100 shadow-sm hover:shadow-md transition"
              >
                <div className="text-4xl mb-5">{feature.icon}</div>
                <h3 className="text-xl font-bold mb-3">
                  {feature.title}
                </h3>
                <p className="text-gray-600 leading-relaxed">
                  {feature.description}
                </p>
              </div>
            ))}
          </div>
        </section>

        {/* How It Works */}
        <section id="how-it-works" className="bg-white py-20 px-6">

          <div className="max-w-5xl mx-auto text-center">
            <h2 className="text-3xl font-bold">
              How PlantDiseaseAI Works
            </h2>

            <div className="grid md:grid-cols-3 gap-10 mt-12">
              {[
                ["01", "Upload Image", "Choose a photograph of your affected plant."],
                ["02", "AI Analysis", "Our trained model analyzes the image."],
                ["03", "Get Insights", "View the prediction and relevant information."],
              ].map(([number, title, description]) => (
                <div key={number}>
                  <div className="text-4xl font-bold text-green-700">
                    {number}
                  </div>
                  <h3 className="font-bold text-xl mt-4">{title}</h3>
                  <p className="text-gray-600 mt-3">{description}</p>
                </div>
              ))}
            </div>
          </div>
        </section>

      </main>

      {/* Footer */}
      <footer className="bg-[#153D2B] text-white px-6 md:px-16 py-10">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row justify-between gap-5">
          <div>
            <h3 className="text-xl font-bold">🌱 PlantDiseaseAI</h3>
            <p className="text-green-100 text-sm mt-2">
              Intelligent plant disease detection and learning.
            </p>
          </div>
          <p className="text-green-100 text-sm">
            © 2026 PlantDiseaseAI. All rights reserved.
          </p>
        </div>
      </footer>

    </div>
  );
}

export default App;
