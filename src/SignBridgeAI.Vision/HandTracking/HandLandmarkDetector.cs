using System;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.HandTracking;

public sealed class HandLandmarkDetectorOptions
{
    public float ConfidenceThreshold { get; init; } = 0.8f;
}

/// <summary>
/// Runs MediaPipe's hand-landmark model (converted to ONNX by the OpenCV Zoo,
/// Apache 2.0 licensed — see /models/handpose_estimation_mediapipe/LICENSE) through
/// ONNX Runtime directly, given one palm detection from <see cref="PalmDetector"/>.
/// Implements the crop/rotate/decode pipeline described in
/// docs/TECHNICAL_DECISIONS.md (section 4) in place of MediaPipe's own graph runtime.
/// </summary>
public sealed class HandLandmarkDetector : IDisposable
{
    private const int InputSize = 224;
    private const string InputName = "input_1";
    private const string LandmarksOutputName = "Identity";
    private const string ConfidenceOutputName = "Identity_1";
    private const string HandednessOutputName = "Identity_2";
    private const string WorldLandmarksOutputName = "Identity_3";

    private const int PalmBaseIndex = 0;
    private const int MiddleFingerBaseIndex = 2;

    private static readonly (double X, double Y) PreRotationShift = (0, 0);
    private const double PreRotationEnlarge = 4.0;
    private static readonly (double X, double Y) MainCropShift = (0, -0.4);
    private const double MainCropEnlarge = 3.0;

    private readonly InferenceSession _session;
    private readonly HandLandmarkDetectorOptions _options;

    public HandLandmarkDetector(string modelPath, HandLandmarkDetectorOptions? options = null)
    {
        if (!System.IO.File.Exists(modelPath))
        {
            throw new ModelLoadException(
                $"Hand landmark model file not found at '{modelPath}'. See README.md for " +
                "where to download the OpenCV Zoo ONNX model files (they are not committed " +
                "to this repository).");
        }

        _options = options ?? new HandLandmarkDetectorOptions();

        try
        {
            _session = new InferenceSession(modelPath);
        }
        catch (Exception ex)
        {
            throw new ModelLoadException($"Failed to load hand landmark model from '{modelPath}'.", ex);
        }
    }

    /// <summary>
    /// Returns the resolved 21-landmark hand, or null if the landmark model's own
    /// confidence for this crop falls below the configured threshold (i.e. the palm
    /// detector found something, but the landmark model does not consider it a hand).
    /// </summary>
    public DetectedHand? Detect(Mat bgrFrame, PalmDetection palm)
    {
        ArgumentNullException.ThrowIfNull(bgrFrame);

        var palmBox = palm.Box;

        using var preCropRgb = CropRotateAndPad(
            bgrFrame, palmBox, PreRotationShift, PreRotationEnlarge, squareToDiagonal: true,
            out var preCropBox, out var preBias, convertToRgb: true);

        var palmBoxAdjusted = new BoxF(
            (float)(palmBox.X1 - preBias.X), (float)(palmBox.Y1 - preBias.Y),
            (float)(palmBox.X2 - preBias.X), (float)(palmBox.Y2 - preBias.Y));

        var adjustedLandmarks = palm.Landmarks
            .Select(l => (X: l.X - preBias.X, Y: l.Y - preBias.Y))
            .ToArray();

        var angle = RotationAngle.ComputeDegrees(
            adjustedLandmarks[PalmBaseIndex], adjustedLandmarks[MiddleFingerBaseIndex]);

        var center = (
            X: (palmBoxAdjusted.X1 + palmBoxAdjusted.X2) / 2.0,
            Y: (palmBoxAdjusted.Y1 + palmBoxAdjusted.Y2) / 2.0);

        var forwardRotation = Affine2x3.FromRotationDegrees(center, angle);

        using var rotationMatrix = AffineToMat(forwardRotation);
        using var rotatedImage = new Mat();
        Cv2.WarpAffine(preCropRgb, rotatedImage, rotationMatrix, preCropRgb.Size());

        var rotatedLandmarkPoints = adjustedLandmarks
            .Select(l => forwardRotation.Apply((l.X, l.Y)))
            .ToArray();
        var rotatedPalmBboxRaw = new BoxF(
            (float)rotatedLandmarkPoints.Min(p => p.X), (float)rotatedLandmarkPoints.Min(p => p.Y),
            (float)rotatedLandmarkPoints.Max(p => p.X), (float)rotatedLandmarkPoints.Max(p => p.Y));

        using var crop = CropRotateAndPad(
            rotatedImage, rotatedPalmBboxRaw, MainCropShift, MainCropEnlarge, squareToDiagonal: false,
            out var rotatedPalmBbox, out _, convertToRgb: false);

        using var resizedCrop = new Mat();
        Cv2.Resize(crop, resizedCrop, new Size(InputSize, InputSize), interpolation: InterpolationFlags.Area);

        var inputTensor = MatToNhwcTensor(resizedCrop, InputSize, InputSize);

        using var results = _session.Run(new[]
        {
            NamedOnnxValue.CreateFromTensor(InputName, inputTensor),
        });

        var confidence = results.First(r => r.Name == ConfidenceOutputName).AsEnumerable<float>().First();
        if (confidence < _options.ConfidenceThreshold)
        {
            return null;
        }

        var handednessRaw = results.First(r => r.Name == HandednessOutputName).AsEnumerable<float>().First();
        var rawLandmarks = results.First(r => r.Name == LandmarksOutputName).AsEnumerable<float>().ToArray();
        var rawWorldLandmarks = results.First(r => r.Name == WorldLandmarksOutputName).AsEnumerable<float>().ToArray();

        var (boundingBox, landmarks, worldLandmarks) = HandLandmarkDecoder.Decode(
            rawLandmarks, rawWorldLandmarks, InputSize, rotatedPalmBbox, angle, forwardRotation, preBias);

        return new DetectedHand(
            boundingBox, landmarks, worldLandmarks,
            handednessRaw >= 0.5f ? Handedness.Right : Handedness.Left,
            confidence);
    }

    /// <summary>
    /// Shift+enlarge the given box (<see cref="BoxTransform.ShiftAndEnlarge"/>), clip it to the
    /// image, crop, and pad to a square — a direct port of `_cropAndPadFromPalm` from the
    /// reference `mp_handpose.py`. Returns the clipped (pre-pad) box and the resulting bias
    /// (how far the padded output's origin is from the original image's origin).
    /// </summary>
    private static Mat CropRotateAndPad(
        Mat image, BoxF box, (double X, double Y) shiftFraction, double enlargeFactor, bool squareToDiagonal,
        out BoxF clippedBox, out (double X, double Y) bias, bool convertToRgb)
    {
        var enlarged = BoxTransform.ShiftAndEnlarge(box, shiftFraction, enlargeFactor);

        var x0 = Math.Clamp((int)enlarged.X1, 0, image.Width);
        var y0 = Math.Clamp((int)enlarged.Y1, 0, image.Height);
        var x1 = Math.Clamp((int)enlarged.X2, 0, image.Width);
        var y1 = Math.Clamp((int)enlarged.Y2, 0, image.Height);
        x1 = Math.Max(x1, x0 + 1);
        y1 = Math.Max(y1, y0 + 1);

        clippedBox = new BoxF(x0, y0, x1, y1);

        using var cropped = new Mat(image, new Rect(x0, y0, x1 - x0, y1 - y0));

        var sideLength = squareToDiagonal
            ? (int)Math.Sqrt((double)cropped.Height * cropped.Height + (double)cropped.Width * cropped.Width)
            : Math.Max(cropped.Height, cropped.Width);

        var padHeight = Math.Max(0, sideLength - cropped.Height);
        var padWidth = Math.Max(0, sideLength - cropped.Width);
        var left = padWidth / 2;
        var top = padHeight / 2;
        var right = padWidth - left;
        var bottom = padHeight - top;

        var padded = new Mat();
        Cv2.CopyMakeBorder(cropped, padded, top, bottom, left, right, BorderTypes.Constant, Scalar.Black);

        bias = (x0 - left, y0 - top);

        if (!convertToRgb)
        {
            return padded;
        }

        var rgb = new Mat();
        Cv2.CvtColor(padded, rgb, ColorConversionCodes.BGR2RGB);
        padded.Dispose();
        return rgb;
    }

    private static Mat AffineToMat(Affine2x3 affine)
    {
        var mat = new Mat(2, 3, MatType.CV_64FC1);
        mat.Set(0, 0, affine.A);
        mat.Set(0, 1, affine.B);
        mat.Set(0, 2, affine.C);
        mat.Set(1, 0, affine.D);
        mat.Set(1, 1, affine.E);
        mat.Set(1, 2, affine.F);
        return mat;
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
