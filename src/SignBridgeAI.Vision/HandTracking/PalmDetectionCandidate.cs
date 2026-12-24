using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.HandTracking;

/// <summary>
/// One decoded palm-detector anchor output, in original-image pixel coordinates,
/// before non-max suppression. <see cref="Landmarks"/> holds the 7 palm keypoints
/// MediaPipe's palm detector emits (wrist, middle-finger-MCP, and the remaining
/// 5 used only to estimate hand orientation) — not the 21 hand landmarks, which
/// come from the separate hand-landmark model.
/// </summary>
public readonly record struct PalmDetectionCandidate(
    BoxF Box,
    (float X, float Y)[] Landmarks,
    float Score);
