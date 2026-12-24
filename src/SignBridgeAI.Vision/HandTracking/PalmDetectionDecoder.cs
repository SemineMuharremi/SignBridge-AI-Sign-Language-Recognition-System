using System;
using System.Collections.Generic;
using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.HandTracking;

/// <summary>
/// Decodes the raw SSD-style output tensors of the MediaPipe palm-detector ONNX
/// model (OpenCV Zoo, Apache 2.0) into image-space candidate boxes/landmarks/scores.
/// This is a direct, faithful port of the numpy math in the reference `mp_palmdet.py`
/// `_postprocess` method — kept free of OpenCvSharp/ONNX Runtime types so it can be
/// unit-tested with small synthetic inputs.
/// </summary>
public static class PalmDetectionDecoder
{
    private const int LandmarksPerAnchor = 7;

    /// <param name="rawScores">Length == anchors.Count. Raw (pre-sigmoid) classifier logits.</param>
    /// <param name="rawBoxDeltas">Length == anchors.Count * 4: (cx, cy, w, h) deltas per anchor.</param>
    /// <param name="rawLandmarkDeltas">Length == anchors.Count * 14: 7 (x, y) pairs per anchor.</param>
    /// <param name="anchors">Normalized anchor centers (fractions of the square input canvas).</param>
    /// <param name="inputSize">The model's fixed square input size (width, height), e.g. (192, 192).</param>
    /// <param name="originalWidth">Width of the frame before letterboxing.</param>
    /// <param name="originalHeight">Height of the frame before letterboxing.</param>
    /// <param name="padLeft">Letterbox left padding, converted back to original-image pixel units.</param>
    /// <param name="padTop">Letterbox top padding, converted back to original-image pixel units.</param>
    public static IReadOnlyList<PalmDetectionCandidate> Decode(
        ReadOnlySpan<float> rawScores,
        ReadOnlySpan<float> rawBoxDeltas,
        ReadOnlySpan<float> rawLandmarkDeltas,
        IReadOnlyList<(float X, float Y)> anchors,
        (int Width, int Height) inputSize,
        int originalWidth,
        int originalHeight,
        float padLeft,
        float padTop)
    {
        if (rawScores.Length != anchors.Count)
        {
            throw new ArgumentException(
                $"Expected {anchors.Count} scores (one per anchor), got {rawScores.Length}.");
        }

        if (rawBoxDeltas.Length != anchors.Count * 4)
        {
            throw new ArgumentException(
                $"Expected {anchors.Count * 4} box-delta values, got {rawBoxDeltas.Length}.");
        }

        if (rawLandmarkDeltas.Length != anchors.Count * LandmarksPerAnchor * 2)
        {
            throw new ArgumentException(
                $"Expected {anchors.Count * LandmarksPerAnchor * 2} landmark-delta values, " +
                $"got {rawLandmarkDeltas.Length}.");
        }

        var scale = Math.Max(originalWidth, originalHeight);
        var results = new List<PalmDetectionCandidate>(anchors.Count);

        for (var i = 0; i < anchors.Count; i++)
        {
            var score = Sigmoid(rawScores[i]);

            var (anchorX, anchorY) = anchors[i];

            var cxDelta = rawBoxDeltas[i * 4 + 0] / inputSize.Width;
            var cyDelta = rawBoxDeltas[i * 4 + 1] / inputSize.Height;
            var wDelta = rawBoxDeltas[i * 4 + 2] / inputSize.Width;
            var hDelta = rawBoxDeltas[i * 4 + 3] / inputSize.Height;

            var x1 = (cxDelta - wDelta / 2f + anchorX) * scale - padLeft;
            var y1 = (cyDelta - hDelta / 2f + anchorY) * scale - padTop;
            var x2 = (cxDelta + wDelta / 2f + anchorX) * scale - padLeft;
            var y2 = (cyDelta + hDelta / 2f + anchorY) * scale - padTop;

            var landmarks = new (float X, float Y)[LandmarksPerAnchor];
            var landmarkBase = i * LandmarksPerAnchor * 2;
            for (var l = 0; l < LandmarksPerAnchor; l++)
            {
                var lx = rawLandmarkDeltas[landmarkBase + l * 2 + 0] / inputSize.Width + anchorX;
                var ly = rawLandmarkDeltas[landmarkBase + l * 2 + 1] / inputSize.Height + anchorY;
                landmarks[l] = (lx * scale - padLeft, ly * scale - padTop);
            }

            results.Add(new PalmDetectionCandidate(new BoxF(x1, y1, x2, y2), landmarks, score));
        }

        return results;
    }

    private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));
}
