using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using OpenCvSharp;

namespace SignBridgeAI.Vision.HandTracking;

public sealed record HandTrackingResult(
    IReadOnlyList<DetectedHand> Hands,
    double PalmDetectionMilliseconds,
    double LandmarkDetectionMilliseconds)
{
    public double TotalMilliseconds => PalmDetectionMilliseconds + LandmarkDetectionMilliseconds;
}

public sealed class HandTrackingPipelineOptions
{
    public required string PalmDetectionModelPath { get; init; }
    public required string HandLandmarkModelPath { get; init; }
    public int MaxHands { get; init; } = 1;
    public PalmDetectorOptions PalmDetectorOptions { get; init; } = new();
    public HandLandmarkDetectorOptions HandLandmarkDetectorOptions { get; init; } = new();
}

/// <summary>
/// End-to-end hand detection: palm detector -> (for each candidate palm) hand
/// landmark model, both running through ONNX Runtime directly (see
/// docs/TECHNICAL_DECISIONS.md section 4). This is the only entry point the rest
/// of the app should need for "give me the hands visible in this frame."
/// </summary>
public sealed class HandTrackingPipeline : IDisposable
{
    private readonly PalmDetector _palmDetector;
    private readonly HandLandmarkDetector _landmarkDetector;
    private readonly int _maxHands;

    public HandTrackingPipeline(HandTrackingPipelineOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        _maxHands = Math.Max(1, options.MaxHands);
        _palmDetector = new PalmDetector(options.PalmDetectionModelPath, options.PalmDetectorOptions);
        _landmarkDetector = new HandLandmarkDetector(options.HandLandmarkModelPath, options.HandLandmarkDetectorOptions);
    }

    public HandTrackingResult Process(Mat bgrFrame)
    {
        var sw = Stopwatch.StartNew();
        var palms = _palmDetector.Detect(bgrFrame);
        var palmMs = sw.Elapsed.TotalMilliseconds;

        sw.Restart();
        var hands = new List<DetectedHand>(Math.Min(_maxHands, palms.Count));
        foreach (var palm in palms.Take(_maxHands))
        {
            var hand = _landmarkDetector.Detect(bgrFrame, palm);
            if (hand is not null)
            {
                hands.Add(hand);
            }
        }

        var landmarkMs = sw.Elapsed.TotalMilliseconds;

        return new HandTrackingResult(hands, palmMs, landmarkMs);
    }

    public void Dispose()
    {
        _palmDetector.Dispose();
        _landmarkDetector.Dispose();
    }
}
