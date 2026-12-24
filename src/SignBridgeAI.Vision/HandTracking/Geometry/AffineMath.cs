using System;

namespace SignBridgeAI.Vision.HandTracking.Geometry;

/// <summary>
/// A 2x3 affine transform, stored row-major as (A, B, C, D, E, F) meaning
/// x' = A*x + B*y + C, y' = D*x + E*y + F — the same layout OpenCV's
/// `getRotationMatrix2D`/`warpAffine` use.
/// </summary>
public readonly record struct Affine2x3(double A, double B, double C, double D, double E, double F)
{
    /// <summary>The rotation-matrix formula OpenCV's <c>cv2.getRotationMatrix2D</c> uses,
    /// reimplemented so the math is directly unit-testable without a native OpenCV call.</summary>
    public static Affine2x3 FromRotationDegrees((double X, double Y) center, double angleDegrees, double scale = 1.0)
    {
        var radians = angleDegrees * Math.PI / 180.0;
        var alpha = scale * Math.Cos(radians);
        var beta = scale * Math.Sin(radians);

        return new Affine2x3(
            alpha, beta, (1 - alpha) * center.X - beta * center.Y,
            -beta, alpha, beta * center.X + (1 - alpha) * center.Y);
    }

    public (double X, double Y) Apply((double X, double Y) point) =>
        (A * point.X + B * point.Y + C, D * point.X + E * point.Y + F);

    /// <summary>
    /// Inverse of an affine transform whose linear part (A,B,D,E) is a pure rotation
    /// (orthonormal, as produced by <see cref="FromRotationDegrees"/> with scale 1) —
    /// the inverse rotation is the transpose, and the inverse translation is -R^T * t.
    /// This is a direct port of the `rotation_component`/`inverted_translation` math in
    /// the reference `mp_handpose.py` postprocessing (OpenCV Zoo, Apache 2.0).
    /// </summary>
    public Affine2x3 InvertRigid()
    {
        // rotation_component = [[A, D], [B, E]] (transpose of the linear part)
        var r00 = A;
        var r01 = D;
        var r10 = B;
        var r11 = E;

        var invC = -(r00 * C + r01 * F);
        var invF = -(r10 * C + r11 * F);

        return new Affine2x3(r00, r01, invC, r10, r11, invF);
    }
}
