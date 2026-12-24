using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.Tests.Geometry;

public class LetterboxTests
{
    [Fact]
    public void SquareImageIntoSquareTarget_NoPadding()
    {
        var result = Letterbox.Compute(sourceWidth: 192, sourceHeight: 192, targetWidth: 192, targetHeight: 192);

        Assert.Equal(1.0, result.Ratio, 3);
        Assert.Equal(192, result.ResizedWidth);
        Assert.Equal(192, result.ResizedHeight);
        Assert.Equal(0, result.PadLeft);
        Assert.Equal(0, result.PadTop);
        Assert.Equal(0, result.PadRight);
        Assert.Equal(0, result.PadBottom);
    }

    [Fact]
    public void WideImage_PadsTopAndBottom()
    {
        // 640x480 into 192x192: ratio = min(192/640, 192/480) = 0.3, resized = 192x144
        var result = Letterbox.Compute(sourceWidth: 640, sourceHeight: 480, targetWidth: 192, targetHeight: 192);

        Assert.Equal(0.3, result.Ratio, 3);
        Assert.Equal(192, result.ResizedWidth);
        Assert.Equal(144, result.ResizedHeight);
        Assert.Equal(0, result.PadLeft);
        Assert.Equal(0, result.PadRight);
        Assert.True(result.PadTop > 0);
        Assert.True(result.PadBottom > 0);
        Assert.Equal(192, result.PadTop + result.PadBottom + result.ResizedHeight);
    }

    [Fact]
    public void TallImage_PadsLeftAndRight()
    {
        var result = Letterbox.Compute(sourceWidth: 480, sourceHeight: 640, targetWidth: 192, targetHeight: 192);

        Assert.Equal(192, result.ResizedHeight);
        Assert.True(result.PadLeft > 0);
        Assert.True(result.PadRight > 0);
        Assert.Equal(192, result.PadLeft + result.PadRight + result.ResizedWidth);
    }

    [Theory]
    [InlineData(0, 100)]
    [InlineData(100, 0)]
    [InlineData(-5, 100)]
    public void InvalidSourceDimensions_Throws(int width, int height)
    {
        Assert.Throws<System.ArgumentOutOfRangeException>(
            () => Letterbox.Compute(width, height, 192, 192));
    }
}
