using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;

namespace SignBridgeAI.Vision.HandTracking.Data;

/// <summary>
/// Loads the 2016 SSD anchor box centers used by MediaPipe's palm detector
/// (192x192 input, strides 8/16/16/16). These values are extracted verbatim
/// from the reference `mp_palmdet.py` postprocessing script published in the
/// OpenCV Zoo (Apache 2.0) alongside the ONNX model — not re-derived — so the
/// decode math matches the model exactly.
/// </summary>
public static class SsdAnchors
{
    private const string ResourceName = "SignBridgeAI.Vision.HandTracking.Data.PalmAnchors.csv";

    private static readonly Lazy<IReadOnlyList<(float X, float Y)>> Cached = new(Load);

    public static IReadOnlyList<(float X, float Y)> PalmDetectorAnchors => Cached.Value;

    private static IReadOnlyList<(float X, float Y)> Load()
    {
        var assembly = typeof(SsdAnchors).Assembly;
        using var stream = assembly.GetManifestResourceStream(ResourceName)
            ?? throw new InvalidOperationException(
                $"Embedded anchor resource '{ResourceName}' was not found in assembly " +
                $"'{assembly.FullName}'. Available resources: " +
                string.Join(", ", assembly.GetManifestResourceNames()));

        using var reader = new StreamReader(stream);
        var anchors = new List<(float X, float Y)>(2016);
        string? line;
        while ((line = reader.ReadLine()) != null)
        {
            if (string.IsNullOrWhiteSpace(line))
            {
                continue;
            }

            var parts = line.Split(',');
            var x = float.Parse(parts[0], CultureInfo.InvariantCulture);
            var y = float.Parse(parts[1], CultureInfo.InvariantCulture);
            anchors.Add((x, y));
        }

        if (anchors.Count != 2016)
        {
            throw new InvalidOperationException(
                $"Expected 2016 palm detector anchors, loaded {anchors.Count}. " +
                "The embedded PalmAnchors.csv resource may be corrupt or out of date.");
        }

        return anchors;
    }
}
