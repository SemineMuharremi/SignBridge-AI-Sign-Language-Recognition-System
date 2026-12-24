using System;

namespace SignBridgeAI.Vision.HandTracking.Geometry;

/// <summary>
/// Computes the in-plane rotation angle needed to make a hand "upright" from two
/// palm keypoints, exactly as the reference `mp_handpose.py` (OpenCV Zoo, Apache 2.0)
/// does — pure trigonometry, no image dependency, so it is directly unit-testable.
/// </summary>
public static class RotationAngle
{
    /// <param name="palmBase">The wrist/palm-base palm keypoint.</param>
    /// <param name="middleFingerBase">The middle-finger-MCP palm keypoint.</param>
    /// <returns>Rotation angle in degrees, normalized to (-180, 180].</returns>
    public static double ComputeDegrees((double X, double Y) palmBase, (double X, double Y) middleFingerBase)
    {
        var dx = middleFingerBase.X - palmBase.X;
        var dy = middleFingerBase.Y - palmBase.Y;

        var radians = Math.PI / 2.0 - Math.Atan2(-dy, dx);
        radians -= 2 * Math.PI * Math.Floor((radians + Math.PI) / (2 * Math.PI));

        return radians * 180.0 / Math.PI;
    }
}
