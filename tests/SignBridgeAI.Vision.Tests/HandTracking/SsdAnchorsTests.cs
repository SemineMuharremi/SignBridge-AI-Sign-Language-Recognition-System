using System.Linq;
using SignBridgeAI.Vision.HandTracking.Data;

namespace SignBridgeAI.Vision.Tests.HandTracking;

public class SsdAnchorsTests
{
    [Fact]
    public void PalmDetectorAnchors_LoadsExactly2016Entries()
    {
        Assert.Equal(2016, SsdAnchors.PalmDetectorAnchors.Count);
    }

    [Fact]
    public void PalmDetectorAnchors_AllValuesAreNormalizedFractions()
    {
        Assert.All(SsdAnchors.PalmDetectorAnchors, a =>
        {
            Assert.InRange(a.X, 0f, 1f);
            Assert.InRange(a.Y, 0f, 1f);
        });
    }

    [Fact]
    public void PalmDetectorAnchors_IsCachedAcrossCalls()
    {
        var first = SsdAnchors.PalmDetectorAnchors;
        var second = SsdAnchors.PalmDetectorAnchors;
        Assert.Same(first, second);
    }
}
