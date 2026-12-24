using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.HandTracking;

public enum Handedness
{
    Left,
    Right,
}

/// <summary>
/// One fully resolved hand: the 21 MediaPipe hand landmarks (wrist=0, thumb=1-4,
/// index=5-8, middle=9-12, ring=13-16, pinky=17-20), in original-frame pixel
/// coordinates for X/Y and model-relative depth for Z.
/// </summary>
public sealed record DetectedHand(
    BoxF BoundingBox,
    (float X, float Y, float Z)[] Landmarks,
    (float X, float Y, float Z)[] WorldLandmarks,
    Handedness Handedness,
    float Confidence)
{
    public const int LandmarkCount = 21;
}
