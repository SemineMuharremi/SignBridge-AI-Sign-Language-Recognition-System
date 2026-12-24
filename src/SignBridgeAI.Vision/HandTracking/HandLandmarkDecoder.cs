using System;
using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.HandTracking;

/// <summary>
/// Pure coordinate math that turns the hand-landmark model's raw, rotated-crop-space
/// output back into original-frame pixel coordinates. Faithful port of the
/// `_postprocess` method in the reference `mp_handpose.py` (OpenCV Zoo, Apache 2.0),
/// kept free of OpenCvSharp/ONNX Runtime types so it is directly unit-testable.
/// </summary>
public static class HandLandmarkDecoder
{
    private const int LandmarkCount = DetectedHand.LandmarkCount;

    private static readonly (double X, double Y) HandBoxShiftFraction = (0, -0.1);
    private const double HandBoxEnlargeFactor = 1.65;

    /// <param name="rawLandmarks">21 (x, y, z) triples in the model's input-pixel space (e.g. 0..224).</param>
    /// <param name="rawWorldLandmarks">21 (x, y, z) triples in the model's metric "world" space.</param>
    /// <param name="inputSize">The landmark model's fixed square input size (e.g. 224).</param>
    /// <param name="rotatedCropBox">The crop box (in the rotated-image coordinate space) the landmark model ran on.</param>
    /// <param name="angleDegrees">The de-rotation angle applied before inference (see <see cref="RotationAngle"/>).</param>
    /// <param name="forwardRotation">The affine transform used to rotate the original frame before cropping.</param>
    /// <param name="padBias">Pixel offset introduced by the earlier crop/pad step, in original-frame pixels.</param>
    public static (BoxF BoundingBox, (float X, float Y, float Z)[] Landmarks, (float X, float Y, float Z)[] WorldLandmarks)
        Decode(
            ReadOnlySpan<float> rawLandmarks,
            ReadOnlySpan<float> rawWorldLandmarks,
            int inputSize,
            BoxF rotatedCropBox,
            double angleDegrees,
            Affine2x3 forwardRotation,
            (double X, double Y) padBias)
    {
        if (rawLandmarks.Length != LandmarkCount * 3)
        {
            throw new ArgumentException($"Expected {LandmarkCount * 3} landmark values, got {rawLandmarks.Length}.");
        }

        if (rawWorldLandmarks.Length != LandmarkCount * 3)
        {
            throw new ArgumentException(
                $"Expected {LandmarkCount * 3} world-landmark values, got {rawWorldLandmarks.Length}.");
        }

        var cropWidth = rotatedCropBox.Width;
        var cropHeight = rotatedCropBox.Height;
        var scaleFactor = Math.Max(cropWidth / inputSize, cropHeight / inputSize);

        var derotation = Affine2x3.FromRotationDegrees((0, 0), angleDegrees);
        var inverseForwardRotation = forwardRotation.InvertRigid();

        var cropCenter = (
            X: (rotatedCropBox.X1 + rotatedCropBox.X2) / 2.0,
            Y: (rotatedCropBox.Y1 + rotatedCropBox.Y2) / 2.0);
        var originalCenter = inverseForwardRotation.Apply(cropCenter);

        var landmarks = new (float X, float Y, float Z)[LandmarkCount];
        var worldLandmarks = new (float X, float Y, float Z)[LandmarkCount];

        var minX = float.MaxValue;
        var minY = float.MaxValue;
        var maxX = float.MinValue;
        var maxY = float.MinValue;

        for (var i = 0; i < LandmarkCount; i++)
        {
            var lx = (rawLandmarks[i * 3 + 0] - inputSize / 2.0) * scaleFactor;
            var ly = (rawLandmarks[i * 3 + 1] - inputSize / 2.0) * scaleFactor;
            var lz = rawLandmarks[i * 3 + 2] * scaleFactor;

            var rotated = derotation.Apply((lx, ly));

            var finalX = (float)(rotated.X + originalCenter.X + padBias.X);
            var finalY = (float)(rotated.Y + originalCenter.Y + padBias.Y);
            landmarks[i] = (finalX, finalY, (float)lz);

            if (finalX < minX) minX = finalX;
            if (finalX > maxX) maxX = finalX;
            if (finalY < minY) minY = finalY;
            if (finalY > maxY) maxY = finalY;

            var wx = rawWorldLandmarks[i * 3 + 0];
            var wy = rawWorldLandmarks[i * 3 + 1];
            var wz = rawWorldLandmarks[i * 3 + 2];
            var rotatedWorld = derotation.Apply((wx, wy));
            worldLandmarks[i] = ((float)rotatedWorld.X, (float)rotatedWorld.Y, wz);
        }

        var landmarkBoundingBox = new BoxF(minX, minY, maxX, maxY);
        var handBoundingBox = BoxTransform.ShiftAndEnlarge(
            landmarkBoundingBox, HandBoxShiftFraction, HandBoxEnlargeFactor);

        return (handBoundingBox, landmarks, worldLandmarks);
    }
}
