using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.Tests.Geometry;

public class BoxTransformTests
{
    [Fact]
    public void NoShiftEnlargeByOne_ReturnsSameBox()
    {
        var box = new BoxF(10, 10, 30, 50);
        var result = BoxTransform.ShiftAndEnlarge(box, (0, 0), 1.0);

        Assert.Equal(box.X1, result.X1, 3);
        Assert.Equal(box.Y1, result.Y1, 3);
        Assert.Equal(box.X2, result.X2, 3);
        Assert.Equal(box.Y2, result.Y2, 3);
    }

    [Fact]
    public void EnlargeByTwo_DoublesWidthAndHeightAboutSameCenter()
    {
        var box = new BoxF(10, 10, 30, 50); // width 20, height 40, center (20, 30)
        var result = BoxTransform.ShiftAndEnlarge(box, (0, 0), 2.0);

        Assert.Equal(40, result.Width, 3);
        Assert.Equal(80, result.Height, 3);
        Assert.Equal(20, (result.X1 + result.X2) / 2, 3);
        Assert.Equal(30, (result.Y1 + result.Y2) / 2, 3);
    }

    [Fact]
    public void ShiftFraction_MovesCenterByFractionOfSize()
    {
        var box = new BoxF(0, 0, 10, 20); // width 10, height 20, original center (5, 10)
        var result = BoxTransform.ShiftAndEnlarge(box, (0, -0.5), 1.0);

        // Both corners shift by -0.5 * height(20) = -10 in y: new corners y=(-10, 10),
        // so the new center is (-10 + 10) / 2 = 0, i.e. the original center (10) moved by -10.
        Assert.Equal(5, (result.X1 + result.X2) / 2, 3);
        Assert.Equal(0, (result.Y1 + result.Y2) / 2, 3);
    }
}
