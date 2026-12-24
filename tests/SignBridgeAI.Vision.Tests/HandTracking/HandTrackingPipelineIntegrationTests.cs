using OpenCvSharp;
using SignBridgeAI.Vision.HandTracking;
using Xunit;

namespace SignBridgeAI.Vision.Tests.HandTracking;

/// <summary>
/// Integration tests that load the real ONNX model files and run them through
/// ONNX Runtime. Unlike the rest of this test project, these are NOT pure unit
/// tests — they require the model files described in README.md 'Required model
/// files' to be present locally (they are intentionally not committed to Git,
/// see .gitignore). They do not require a camera: they run against a synthetic
/// image, so "no hand detected" is the expected, correct result for that input,
/// not a failure. Actual webcam verification is manual (see README.md and the
/// Phase 1 report for how that was carried out).
/// </summary>
[Trait("Category", "RequiresModelFiles")]
public class HandTrackingPipelineIntegrationTests
{
    [Fact]
    public void PalmDetectionModel_LoadsAndRunsWithoutThrowing_OnBlankImage()
    {
        var modelPath = ModelLocator.FindPalmDetectionModel();
        Assert.True(
            modelPath is not null,
            "Palm detection model not found under /models. Download it per README.md before running this test.");

        using var detector = new PalmDetector(modelPath!);
        using var blankFrame = new Mat(480, 640, MatType.CV_8UC3, Scalar.Black);

        var detections = detector.Detect(blankFrame);

        // A blank frame has no hand in it — the correct, non-fabricated result is zero
        // detections, not a crash and not a hallucinated box.
        Assert.Empty(detections);
    }

    [Fact]
    public void HandTrackingPipeline_LoadsBothModels_AndReturnsNoHandsOnBlankFrame()
    {
        var palmModelPath = ModelLocator.FindPalmDetectionModel();
        var handModelPath = ModelLocator.FindHandLandmarkModel();
        Assert.True(
            palmModelPath is not null && handModelPath is not null,
            "Model files not found under /models. Download them per README.md before running this test.");

        using var pipeline = new HandTrackingPipeline(new HandTrackingPipelineOptions
        {
            PalmDetectionModelPath = palmModelPath!,
            HandLandmarkModelPath = handModelPath!,
        });

        using var blankFrame = new Mat(480, 640, MatType.CV_8UC3, Scalar.Black);
        var result = pipeline.Process(blankFrame);

        Assert.Empty(result.Hands);
        Assert.True(result.PalmDetectionMilliseconds >= 0);
    }

    [Fact]
    public void PalmDetector_MissingModelFile_ThrowsModelLoadException()
    {
        Assert.Throws<ModelLoadException>(() => new PalmDetector("does-not-exist.onnx"));
    }
}
