using System.Collections.Generic;
using SignBridgeAI.Vision.HandTracking.Geometry;

namespace SignBridgeAI.Vision.Tests.Geometry;

public class NonMaxSuppressionTests
{
    [Fact]
    public void Iou_IdenticalBoxes_IsOne()
    {
        var box = new BoxF(0, 0, 10, 10);
        Assert.Equal(1f, NonMaxSuppression.Iou(box, box), 4);
    }

    [Fact]
    public void Iou_NonOverlappingBoxes_IsZero()
    {
        var a = new BoxF(0, 0, 10, 10);
        var b = new BoxF(20, 20, 30, 30);
        Assert.Equal(0f, NonMaxSuppression.Iou(a, b));
    }

    [Fact]
    public void Iou_HalfOverlap_IsOneThird()
    {
        var a = new BoxF(0, 0, 10, 10);
        var b = new BoxF(5, 0, 15, 10);
        // intersection = 5x10 = 50, union = 100+100-50 = 150 -> 1/3
        Assert.Equal(1f / 3f, NonMaxSuppression.Iou(a, b), 4);
    }

    [Fact]
    public void Suppress_KeepsHighestScoringBoxAndDropsOverlapping()
    {
        var boxes = new List<BoxF>
        {
            new(0, 0, 10, 10),   // index 0, overlaps index 1 heavily
            new(1, 1, 11, 11),   // index 1, higher score, should win
            new(50, 50, 60, 60), // index 2, far away, independent
        };
        var scores = new List<float> { 0.6f, 0.9f, 0.7f };

        var kept = NonMaxSuppression.Suppress(boxes, scores, scoreThreshold: 0.5f, iouThreshold: 0.3f, topK: 10);

        Assert.Equal(2, kept.Count);
        Assert.Contains(1, kept);
        Assert.Contains(2, kept);
        Assert.DoesNotContain(0, kept);
    }

    [Fact]
    public void Suppress_BelowScoreThreshold_IsDropped()
    {
        var boxes = new List<BoxF> { new(0, 0, 10, 10) };
        var scores = new List<float> { 0.1f };

        var kept = NonMaxSuppression.Suppress(boxes, scores, scoreThreshold: 0.5f, iouThreshold: 0.3f, topK: 10);

        Assert.Empty(kept);
    }

    [Fact]
    public void Suppress_MismatchedLengths_Throws()
    {
        var boxes = new List<BoxF> { new(0, 0, 10, 10) };
        var scores = new List<float> { 0.5f, 0.6f };

        Assert.Throws<System.ArgumentException>(
            () => NonMaxSuppression.Suppress(boxes, scores, 0.5f, 0.3f, 10));
    }
}
