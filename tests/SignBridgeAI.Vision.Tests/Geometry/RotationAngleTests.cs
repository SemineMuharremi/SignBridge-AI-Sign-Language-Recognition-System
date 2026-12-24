using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.Tests.Geometry;

public class RotationAngleTests
{
    [Fact]
    public void FingerPointingStraightUp_IsZeroDegrees()
    {
        // In image coordinates (y grows downward), "up" is a smaller y.
        var palmBase = (0.0, 10.0);
        var middleFingerBase = (0.0, 0.0);

        var angle = RotationAngle.ComputeDegrees(palmBase, middleFingerBase);

        Assert.Equal(0.0, angle, 2);
    }

    [Fact]
    public void FingerPointingRight_Is90Or270Degrees()
    {
        var palmBase = (0.0, 0.0);
        var middleFingerBase = (10.0, 0.0);

        var angle = RotationAngle.ComputeDegrees(palmBase, middleFingerBase);

        // Normalized to (-180, 180]; a rightward-pointing hand should be +/-90.
        Assert.Equal(90.0, System.Math.Abs(angle), 2);
    }

    [Fact]
    public void FingerPointingDown_Is180Degrees()
    {
        var palmBase = (0.0, 0.0);
        var middleFingerBase = (0.0, 10.0);

        var angle = RotationAngle.ComputeDegrees(palmBase, middleFingerBase);

        Assert.Equal(180.0, System.Math.Abs(angle), 2);
    }

    [Fact]
    public void ResultIsAlwaysInNormalizedRange()
    {
        var angle = RotationAngle.ComputeDegrees((100, 100), (-50, 300));
        Assert.InRange(angle, -180.0, 180.0);
    }
}
