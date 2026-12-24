using System;
using System.IO;

namespace SignBridgeAI.Vision.HandTracking;

/// <summary>
/// Locates the ONNX model files under the repository's `/models` directory. Model
/// files are intentionally not committed to Git (see .gitignore and README.md) —
/// this searches upward from the running application's base directory so the app
/// finds them in a normal local dev checkout without a hardcoded absolute path.
/// </summary>
public static class ModelLocator
{
    public const string PalmDetectionRelativePath =
        "models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx";

    public const string HandLandmarkRelativePath =
        "models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx";

    /// <summary>
    /// Searches upward from <paramref name="startDirectory"/> (defaulting to the running
    /// app's base directory) for a `models` folder, up to <paramref name="maxLevelsUp"/> levels.
    /// </summary>
    public static string? FindRepositoryRoot(string? startDirectory = null, int maxLevelsUp = 8)
    {
        var dir = new DirectoryInfo(startDirectory ?? AppContext.BaseDirectory);

        for (var i = 0; i <= maxLevelsUp && dir is not null; i++, dir = dir.Parent)
        {
            if (Directory.Exists(Path.Combine(dir.FullName, "models")))
            {
                return dir.FullName;
            }
        }

        return null;
    }

    public static string? FindPalmDetectionModel(string? startDirectory = null) =>
        Combine(FindRepositoryRoot(startDirectory), PalmDetectionRelativePath);

    public static string? FindHandLandmarkModel(string? startDirectory = null) =>
        Combine(FindRepositoryRoot(startDirectory), HandLandmarkRelativePath);

    private static string? Combine(string? root, string relativePath) =>
        root is null ? null : Path.Combine(root, relativePath.Replace('/', Path.DirectorySeparatorChar));
}
