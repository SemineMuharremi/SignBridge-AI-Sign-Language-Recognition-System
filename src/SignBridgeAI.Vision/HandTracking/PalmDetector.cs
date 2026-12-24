using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using SignBridgeAI.Vision.HandTracking.Data;
using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.HandTracking;

public sealed record PalmDetection(BoxF Box, (float X, float Y)[] Landmarks, float Score);

public sealed class PalmDetectorOptions
{
    public float ScoreThreshold { get; init; } = 0.5f;
    public float NmsIouThreshold { get; init; } = 0.3f;
    public int TopK { get; init; } = 5000;
}

/// <summary>
/// Runs MediaPipe's palm-detector model (converted to ONNX by the OpenCV Zoo,
/// Apache 2.0 licensed — see /models/palm_detection_mediapipe/LICENSE) through
/// ONNX Runtime directly, implementing the detector's pre/postprocessing in C#
/// since no MediaPipe graph runtime is used (see docs/TECHNICAL_DECISIONS.md, section 4).
/// </summary>
public sealed class PalmDetector : IDisposable
{
    private const int InputWidth = 192;
    private const int InputHeight = 192;
    private const string InputName = "input_1";
    private const string BoxAndLandmarkOutputName = "Identity";
    private const string ScoreOutputName = "Identity_1";

    private readonly InferenceSession _session;
    private readonly PalmDetectorOptions _options;
    private readonly IReadOnlyList<(float X, float Y)> _anchors;

    public PalmDetector(string modelPath, PalmDetectorOptions? options = null)
    {
        if (!System.IO.File.Exists(modelPath))
        {
            throw new ModelLoadException(
                $"Palm detector model file not found at '{modelPath}'. See README.md for " +
                "where to download the OpenCV Zoo ONNX model files (they are not committed " +
                "to this repository).");
        }

        _options = options ?? new PalmDetectorOptions();
        _anchors = SsdAnchors.PalmDetectorAnchors;

        try
        {
            _session = new InferenceSession(modelPath);
        }
        catch (Exception ex)
        {
            throw new ModelLoadException(
                $"Failed to load palm detector model from '{modelPath}'.", ex);
        }
    }

    /// <summary>
    /// Detects palms in a BGR frame (as produced by OpenCvSharp's VideoCapture) and
    /// returns results in the frame's own pixel coordinate space, already NMS-filtered.
    /// Returns an empty list — never null, never a fabricated detection — when no
    /// hand is visible.
    /// </summary>
    public IReadOnlyList<PalmDetection> Detect(Mat bgrFrame)
    {
        ArgumentNullException.ThrowIfNull(bgrFrame);
        if (bgrFrame.Empty())
        {
            return Array.Empty<PalmDetection>();
        }

        var originalWidth = bgrFrame.Width;
        var originalHeight = bgrFrame.Height;

        var letterbox = Letterbox.Compute(originalWidth, originalHeight, InputWidth, InputHeight);

        using var resized = new Mat();
        Cv2.Resize(bgrFrame, resized, new Size(letterbox.ResizedWidth, letterbox.ResizedHeight));

        using var padded = new Mat();
        Cv2.CopyMakeBorder(
            resized, padded,
            letterbox.PadTop, letterbox.PadBottom, letterbox.PadLeft, letterbox.PadRight,
            BorderTypes.Constant, Scalar.Black);

        using var rgb = new Mat();
        Cv2.CvtColor(padded, rgb, ColorConversionCodes.BGR2RGB);

        var inputTensor = MatToNhwcTensor(rgb, InputWidth, InputHeight);

        // Reference mp_palmdet.py divides its computed pad_bias by `ratio` to convert it
        // from input-canvas pixel units back to original-image pixel units.
        var padBiasX = letterbox.PadLeft / (float)letterbox.Ratio;
        var padBiasY = letterbox.PadTop / (float)letterbox.Ratio;

        using var results = _session.Run(new[]
        {
            NamedOnnxValue.CreateFromTensor(InputName, inputTensor),
        });

        var boxAndLandmarks = results.First(r => r.Name == BoxAndLandmarkOutputName)
            .AsTensor<float>();
        var scoreTensor = results.First(r => r.Name == ScoreOutputName).AsTensor<float>();

        var anchorCount = _anchors.Count;
        var rawScores = new float[anchorCount];
        var rawBoxDeltas = new float[anchorCount * 4];
        var rawLandmarkDeltas = new float[anchorCount * 14];

        for (var i = 0; i < anchorCount; i++)
        {
            rawScores[i] = scoreTensor[0, i, 0];
            for (var j = 0; j < 4; j++)
            {
                rawBoxDeltas[i * 4 + j] = boxAndLandmarks[0, i, j];
            }

            for (var j = 0; j < 14; j++)
            {
                rawLandmarkDeltas[i * 14 + j] = boxAndLandmarks[0, i, 4 + j];
            }
        }

        var candidates = PalmDetectionDecoder.Decode(
            rawScores, rawBoxDeltas, rawLandmarkDeltas, _anchors,
            (InputWidth, InputHeight), originalWidth, originalHeight, padBiasX, padBiasY);

        var boxes = candidates.Select(c => c.Box).ToList();
        var scores = candidates.Select(c => c.Score).ToList();

        var keepIndices = NonMaxSuppression.Suppress(
            boxes, scores, _options.ScoreThreshold, _options.NmsIouThreshold, _options.TopK);

        return keepIndices
            .Select(i => new PalmDetection(candidates[i].Box, candidates[i].Landmarks, candidates[i].Score))
            .ToList();
    }

    private static DenseTensor<float> MatToNhwcTensor(Mat rgb8u, int width, int height)
    {
        var tensor = new DenseTensor<float>(new[] { 1, height, width, 3 });
        for (var y = 0; y < height; y++)
        {
            for (var x = 0; x < width; x++)
            {
                var pixel = rgb8u.At<Vec3b>(y, x);
                tensor[0, y, x, 0] = pixel.Item0 / 255f;
                tensor[0, y, x, 1] = pixel.Item1 / 255f;
                tensor[0, y, x, 2] = pixel.Item2 / 255f;
            }
        }

        return tensor;
    }

    public void Dispose() => _session.Dispose();
}

public sealed class ModelLoadException(string message, Exception? inner = null) : Exception(message, inner);
