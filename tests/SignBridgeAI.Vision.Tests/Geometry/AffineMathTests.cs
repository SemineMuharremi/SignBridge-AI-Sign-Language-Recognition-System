using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.Tests.Geometry;

public class AffineMathTests
{
    [Fact]
    public void FromRotationDegrees_ZeroAngle_IsIdentity()
    {
        var m = Affine2x3.FromRotationDegrees((50, 50), 0);
        var (x, y) = m.Apply((12, 34));

        Assert.Equal(12, x, 3);
        Assert.Equal(34, y, 3);
    }

    [Fact]
    public void FromRotationDegrees_90DegreesAboutOrigin_RotatesPointCounterClockwise()
    {
        var m = Affine2x3.FromRotationDegrees((0, 0), 90);
        var (x, y) = m.Apply((1, 0));

        // alpha=cos(90)=0, beta=sin(90)=1 -> x' = alpha*1 + beta*0 = 0, y' = -beta*1 + alpha*0 = -1.
        // In image coordinates (y grows downward), a point on the positive x-axis ("east")
        // rotated 90 degrees counter-clockwise lands on the negative y-axis ("up the screen"),
        // matching OpenCV's own getRotationMatrix2D convention.
        Assert.Equal(0, x, 3);
        Assert.Equal(-1, y, 3);
    }

    [Fact]
    public void FromRotationDegrees_RotationAboutNonOriginCenter_FixesCenter()
    {
        var center = (10.0, 20.0);
        var m = Affine2x3.FromRotationDegrees(center, 37);
        var (x, y) = m.Apply(center);

        Assert.Equal(center.Item1, x, 3);
        Assert.Equal(center.Item2, y, 3);
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(30.0)]
    [InlineData(-75.0)]
    [InlineData(123.4)]
    public void InvertRigid_ComposedWithForward_IsIdentity(double angle)
    {
        var center = (15.0, -8.0);
        var forward = Affine2x3.FromRotationDegrees(center, angle);
        var inverse = forward.InvertRigid();

        var original = (3.5, -42.0);
        var transformed = forward.Apply(original);
        var roundTripped = inverse.Apply(transformed);

        Assert.Equal(original.Item1, roundTripped.X, 3);
        Assert.Equal(original.Item2, roundTripped.Y, 3);
    }
}
