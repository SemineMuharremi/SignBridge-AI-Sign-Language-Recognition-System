using System;
using System.Collections.Generic;
using SignBridgeAI.Vision.HandTracking;

namespace SignBridgeAI.Vision.Tests.HandTracking;

public class PalmDetectionDecoderTests
{
    [Fact]
    public void SingleAnchor_NoDelta_NoPadding_ScalesAnchorToImageSize()
    {
        // One anchor at the exact center of the 192x192 canvas, zero deltas:
        // the decoded box/landmarks should sit exactly at the anchor's fractional
        // position scaled into a square image's pixel space.
        var anchors = new List<(float X, float Y)> { (0.5f, 0.5f) };
        var rawScores = new float[] { 0f }; // sigmoid(0) = 0.5
        var rawBoxDeltas = new float[] { 0f, 0f, 0f, 0f }; // cx, cy, w, h deltas all zero
        var rawLandmarkDeltas = new float[14]; // all zero

        var result = PalmDetectionDecoder.Decode(
            rawScores, rawBoxDeltas, rawLandmarkDeltas, anchors,
            inputSize: (192, 192), originalWidth: 200, originalHeight: 200,
            padLeft: 0, padTop: 0);

        Assert.Single(result);
        var candidate = result[0];

        Assert.Equal(0.5f, candidate.Score, 4); // sigmoid(0) == 0.5

        // scale = max(200,200) = 200; with zero w/h delta, box collapses to a point
        // at anchor (0.5, 0.5) * 200 = (100, 100).
        Assert.Equal(100f, candidate.Box.X1, 2);
        Assert.Equal(100f, candidate.Box.Y1, 2);
        Assert.Equal(100f, candidate.Box.X2, 2);
        Assert.Equal(100f, candidate.Box.Y2, 2);

        foreach (var (x, y) in candidate.Landmarks)
        {
            Assert.Equal(100f, x, 2);
            Assert.Equal(100f, y, 2);
        }
    }

    [Fact]
    public void SingleAnchor_WithBoxSize_ProducesExpectedWidthHeight()
    {
        var anchors = new List<(float X, float Y)> { (0.5f, 0.5f) };
        var rawScores = new float[] { 0f };
        // w,h deltas of (inputSize/2 = 96) each -> after /inputSize -> 0.5 fractional size
        // -> scaled by 200 -> 100px width/height.
        var rawBoxDeltas = new float[] { 0f, 0f, 96f, 96f };
        var rawLandmarkDeltas = new float[14];

        var result = PalmDetectionDecoder.Decode(
            rawScores, rawBoxDeltas, rawLandmarkDeltas, anchors,
            inputSize: (192, 192), originalWidth: 200, originalHeight: 200,
            padLeft: 0, padTop: 0);

        var box = result[0].Box;
        Assert.Equal(100f, box.Width, 1);
        Assert.Equal(100f, box.Height, 1);
    }

    [Fact]
    public void PadBias_ShiftsBoxBackByPaddingAmount()
    {
        var anchors = new List<(float X, float Y)> { (0.5f, 0.5f) };
        var rawScores = new float[] { 0f };
        var rawBoxDeltas = new float[4];
        var rawLandmarkDeltas = new float[14];

        var result = PalmDetectionDecoder.Decode(
            rawScores, rawBoxDeltas, rawLandmarkDeltas, anchors,
            inputSize: (192, 192), originalWidth: 200, originalHeight: 200,
            padLeft: 10, padTop: 5);

        var box = result[0].Box;
        Assert.Equal(90f, box.X1, 2); // 100 - 10
        Assert.Equal(95f, box.Y1, 2); // 100 - 5
    }

    [Fact]
    public void MismatchedAnchorAndScoreCount_Throws()
    {
        var anchors = new List<(float X, float Y)> { (0.5f, 0.5f), (0.1f, 0.1f) };
        var rawScores = new float[] { 0f }; // only one score for two anchors

        Assert.Throws<ArgumentException>(() => PalmDetectionDecoder.Decode(
            rawScores, new float[8], new float[28], anchors,
            inputSize: (192, 192), originalWidth: 200, originalHeight: 200,
            padLeft: 0, padTop: 0));
    }
}
