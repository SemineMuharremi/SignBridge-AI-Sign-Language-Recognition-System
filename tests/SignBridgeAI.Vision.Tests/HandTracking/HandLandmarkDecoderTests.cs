using System;
using SignBridgeAI.Vision.HandTracking;
using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.Tests.HandTracking;

public class HandLandmarkDecoderTests
{
    [Fact]
    public void ZeroAngle_IdentityRotation_LandmarkAtModelCenter_MapsToCropBoxCenter()
    {
        // With angle 0, the forward rotation is the identity transform (translation-free,
        // since (1 - cos(0)) == 0), so a landmark the model reports as exactly the center
        // of its 224x224 input should land exactly at the center of the crop box in
        // "original frame" coordinates, with no additional rotation.
        var rawLandmarks = new float[21 * 3];
        var rawWorld = new float[21 * 3];
        for (var i = 0; i < 21; i++)
        {
            rawLandmarks[i * 3 + 0] = 112f; // x = center of 224 input
            rawLandmarks[i * 3 + 1] = 112f; // y = center
            rawLandmarks[i * 3 + 2] = 0f;
        }

        var cropBox = new BoxF(0, 0, 224, 224);
        var identity = Affine2x3.FromRotationDegrees((0, 0), 0);

        var (boundingBox, landmarks, _) = HandLandmarkDecoder.Decode(
            rawLandmarks, rawWorld, inputSize: 224, rotatedCropBox: cropBox,
            angleDegrees: 0, forwardRotation: identity, padBias: (0, 0));

        foreach (var (x, y, _) in landmarks)
        {
            Assert.Equal(112f, x, 1);
            Assert.Equal(112f, y, 1);
        }

        // All landmarks coincide -> the raw landmark bounding box collapses to that single
        // point (zero width/height), so the HAND_BOX_SHIFT_VECTOR/ENLARGE_FACTOR applied on
        // top of it (both scaled by width/height) have no effect: center stays at (112, 112).
        var centerX = (boundingBox.X1 + boundingBox.X2) / 2;
        var centerY = (boundingBox.Y1 + boundingBox.Y2) / 2;
        Assert.Equal(112f, centerX, 1);
        Assert.Equal(112f, centerY, 1);
    }

    [Fact]
    public void PadBias_ShiftsAllLandmarksByThatAmount()
    {
        var rawLandmarks = new float[21 * 3];
        var rawWorld = new float[21 * 3];
        for (var i = 0; i < 21; i++)
        {
            rawLandmarks[i * 3 + 0] = 112f;
            rawLandmarks[i * 3 + 1] = 112f;
        }

        var cropBox = new BoxF(0, 0, 224, 224);
        var identity = Affine2x3.FromRotationDegrees((0, 0), 0);

        var (_, landmarks, _) = HandLandmarkDecoder.Decode(
            rawLandmarks, rawWorld, inputSize: 224, rotatedCropBox: cropBox,
            angleDegrees: 0, forwardRotation: identity, padBias: (20, 30));

        Assert.Equal(132f, landmarks[0].X, 1); // 112 + 20
        Assert.Equal(142f, landmarks[0].Y, 1); // 112 + 30
    }

    [Fact]
    public void WrongLandmarkArrayLength_Throws()
    {
        var cropBox = new BoxF(0, 0, 224, 224);
        var identity = Affine2x3.FromRotationDegrees((0, 0), 0);

        Assert.Throws<ArgumentException>(() => HandLandmarkDecoder.Decode(
            new float[10], new float[63], 224, cropBox, 0, identity, (0, 0)));
    }
}
