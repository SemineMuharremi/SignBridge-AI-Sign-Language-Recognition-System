namespace SignBridgeAI.Vision.HandTracking.Geometry;

/// <summary>
/// Shift-then-enlarge box adjustment used repeatedly by MediaPipe's hand pipeline
/// (to go from a raw detection box to a crop region biased toward where the rest of
/// the hand actually is). Pure port of the shared math in `_cropAndPadFromPalm` and
/// the final hand-bbox computation in the reference `mp_handpose.py` (Apache 2.0).
/// </summary>
public static class BoxTransform
{
    public static BoxF ShiftAndEnlarge(BoxF box, (double X, double Y) shiftFraction, double enlargeFactor)
    {
        var width = box.Width;
        var height = box.Height;

        var shiftedX1 = box.X1 + shiftFraction.X * width;
        var shiftedY1 = box.Y1 + shiftFraction.Y * height;
        var shiftedX2 = box.X2 + shiftFraction.X * width;
        var shiftedY2 = box.Y2 + shiftFraction.Y * height;

        var centerX = (shiftedX1 + shiftedX2) / 2.0;
        var centerY = (shiftedY1 + shiftedY2) / 2.0;
        var halfWidth = (shiftedX2 - shiftedX1) * enlargeFactor / 2.0;
        var halfHeight = (shiftedY2 - shiftedY1) * enlargeFactor / 2.0;

        return new BoxF(
            (float)(centerX - halfWidth), (float)(centerY - halfHeight),
            (float)(centerX + halfWidth), (float)(centerY + halfHeight));
    }
}
