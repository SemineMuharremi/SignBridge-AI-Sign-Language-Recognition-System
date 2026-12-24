namespace SignBridgeAI.Vision.HandTracking.Geometry;

/// <summary>
/// Result of fitting a source image into a fixed target size while preserving aspect
/// ratio, padding the remainder ("letterboxing"). Mirrors the `_preprocess` padding
/// math in MediaPipe's reference `mp_palmdet.py` (OpenCV Zoo, Apache 2.0) exactly.
/// </summary>
public readonly record struct LetterboxResult(
    double Ratio,
    int ResizedWidth,
    int ResizedHeight,
    int PadLeft,
    int PadTop,
    int PadRight,
    int PadBottom);

public static class Letterbox
{
    /// <summary>
    /// Computes the resize ratio and symmetric padding needed to fit a
    /// <paramref name="sourceWidth"/> x <paramref name="sourceHeight"/> image into
    /// <paramref name="targetWidth"/> x <paramref name="targetHeight"/> without
    /// distorting the aspect ratio.
    /// </summary>
    public static LetterboxResult Compute(
        int sourceWidth, int sourceHeight, int targetWidth, int targetHeight)
    {
        if (sourceWidth <= 0 || sourceHeight <= 0)
        {
            throw new System.ArgumentOutOfRangeException(
                nameof(sourceWidth), "Source dimensions must be positive.");
        }

        if (targetWidth <= 0 || targetHeight <= 0)
        {
            throw new System.ArgumentOutOfRangeException(
                nameof(targetWidth), "Target dimensions must be positive.");
        }

        // Matches: ratio = min(input_size / image.shape[:2]) in mp_palmdet.py,
        // where image.shape[:2] is (height, width) and input_size is (width, height) —
        // the two axes play symmetric roles, so min(w_ratio, h_ratio) is equivalent.
        var widthRatio = (double)targetWidth / sourceWidth;
        var heightRatio = (double)targetHeight / sourceHeight;
        var ratio = System.Math.Min(widthRatio, heightRatio);

        var resizedWidth = (int)(sourceWidth * ratio);
        var resizedHeight = (int)(sourceHeight * ratio);

        var padWidth = targetWidth - resizedWidth;
        var padHeight = targetHeight - resizedHeight;

        var left = padWidth / 2;
        var top = padHeight / 2;
        var right = padWidth - left;
        var bottom = padHeight - top;

        return new LetterboxResult(ratio, resizedWidth, resizedHeight, left, top, right, bottom);
    }
}
