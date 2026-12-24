using System;
using System.Collections.Generic;
using System.Linq;

namespace SignBridgeAI.Vision.HandTracking.Geometry;

public readonly record struct BoxF(float X1, float Y1, float X2, float Y2)
{
    public float Width => X2 - X1;
    public float Height => Y2 - Y1;
    public float Area => Math.Max(0f, Width) * Math.Max(0f, Height);
}

/// <summary>
/// Greedy, score-ordered non-max suppression — a plain C# reimplementation of
/// `cv.dnn.NMSBoxes`'s behavior (used by the reference `mp_palmdet.py`), kept
/// dependency-free so it is directly unit-testable with synthetic boxes.
/// </summary>
public static class NonMaxSuppression
{
    /// <summary>
    /// Returns the indices (into <paramref name="boxes"/>/<paramref name="scores"/>) to keep,
    /// ordered by descending score.
    /// </summary>
    public static IReadOnlyList<int> Suppress(
        IReadOnlyList<BoxF> boxes,
        IReadOnlyList<float> scores,
        float scoreThreshold,
        float iouThreshold,
        int topK)
    {
        if (boxes.Count != scores.Count)
        {
            throw new ArgumentException("boxes and scores must have the same length.");
        }

        var candidates = Enumerable.Range(0, boxes.Count)
            .Where(i => scores[i] >= scoreThreshold)
            .OrderByDescending(i => scores[i])
            .Take(topK)
            .ToList();

        var kept = new List<int>();

        foreach (var index in candidates)
        {
            var overlapsKept = false;
            foreach (var keptIndex in kept)
            {
                if (Iou(boxes[index], boxes[keptIndex]) > iouThreshold)
                {
                    overlapsKept = true;
                    break;
                }
            }

            if (!overlapsKept)
            {
                kept.Add(index);
            }
        }

        return kept;
    }

    public static float Iou(BoxF a, BoxF b)
    {
        var x1 = Math.Max(a.X1, b.X1);
        var y1 = Math.Max(a.Y1, b.Y1);
        var x2 = Math.Min(a.X2, b.X2);
        var y2 = Math.Min(a.Y2, b.Y2);

        var intersectionWidth = Math.Max(0f, x2 - x1);
        var intersectionHeight = Math.Max(0f, y2 - y1);
        var intersection = intersectionWidth * intersectionHeight;

        var union = a.Area + b.Area - intersection;
        return union <= 0f ? 0f : intersection / union;
    }
}
