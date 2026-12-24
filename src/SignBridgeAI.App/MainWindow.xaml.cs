using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Windows;
using System.Windows.Media.Imaging;
using OpenCvSharp;
using OpenCvSharp.WpfExtensions;
using CvPoint = OpenCvSharp.Point;
using SignBridgeAI.Vision.Camera;
using SignBridgeAI.Vision.HandTracking;

namespace SignBridgeAI.App;

/// <summary>
/// Interaction logic for MainWindow.xaml
/// </summary>
public partial class MainWindow : System.Windows.Window
{
    private CameraCaptureService? _camera;
    private HandTrackingPipeline? _pipeline;

    // FPS is measured over a rolling 1-second window of actual camera frames delivered,
    // not assumed from a configured target — see docs note in README "Performance" section.
    private readonly Stopwatch _fpsWindow = Stopwatch.StartNew();
    private int _framesInWindow;
    private double _lastMeasuredFps;

    public MainWindow()
    {
        InitializeComponent();
    }

    private void StartButton_Click(object sender, RoutedEventArgs e)
    {
        CameraUnavailableText.Visibility = Visibility.Collapsed;

        var palmModelPath = ModelLocator.FindPalmDetectionModel();
        var handModelPath = ModelLocator.FindHandLandmarkModel();

        if (palmModelPath is null || handModelPath is null)
        {
            ShowFatalStatus(
                "Model files not found. See README.md 'Required model files' for where to " +
                "download the OpenCV Zoo ONNX models into /models.");
            return;
        }

        try
        {
            _pipeline = new HandTrackingPipeline(new HandTrackingPipelineOptions
            {
                PalmDetectionModelPath = palmModelPath,
                HandLandmarkModelPath = handModelPath,
            });
        }
        catch (ModelLoadException ex)
        {
            ShowFatalStatus($"Failed to load detection models: {ex.Message}");
            return;
        }

        _camera = new CameraCaptureService();
        _camera.FrameReady += Camera_FrameReady;
        _camera.CaptureFaulted += Camera_CaptureFaulted;

        try
        {
            _camera.Start();
        }
        catch (CameraUnavailableException ex)
        {
            ShowFatalStatus(ex.Message);
            _camera.Dispose();
            _camera = null;
            _pipeline.Dispose();
            _pipeline = null;
            return;
        }

        StatusText.Text = "Running";
        StartButton.IsEnabled = false;
        StopButton.IsEnabled = true;
        _framesInWindow = 0;
        _fpsWindow.Restart();
    }

    private void StopButton_Click(object sender, RoutedEventArgs e) => StopCamera();

    private void StopCamera()
    {
        if (_camera is not null)
        {
            _camera.FrameReady -= Camera_FrameReady;
            _camera.CaptureFaulted -= Camera_CaptureFaulted;
            _camera.Dispose();
            _camera = null;
        }

        _pipeline?.Dispose();
        _pipeline = null;

        StatusText.Text = "Stopped";
        StartButton.IsEnabled = true;
        StopButton.IsEnabled = false;
        FpsText.Text = "FPS: —";
        LatencyText.Text = "Detection: — ms";
        HandCountText.Text = "Hands: 0";
        NoHandOverlayText.Visibility = Visibility.Collapsed;
    }

    private void Camera_CaptureFaulted(object? sender, Exception ex)
    {
        Dispatcher.Invoke(() => ShowFatalStatus($"Camera error during capture: {ex.Message}"));
    }

    private void Camera_FrameReady(object? sender, FrameReadyEventArgs e)
    {
        // Runs on the dedicated camera capture thread (see CameraCaptureService),
        // never the UI thread — inference happens here so a slow model never
        // blocks WPF's message loop.
        var pipeline = _pipeline;
        if (pipeline is null)
        {
            return;
        }

        HandTrackingResult result;
        try
        {
            result = pipeline.Process(e.Frame);
        }
        catch (Exception ex)
        {
            Dispatcher.Invoke(() => ShowFatalStatus($"Detection error: {ex.Message}"));
            return;
        }

        DrawOverlay(e.Frame, result);

        var bitmap = e.Frame.ToBitmapSource();
        bitmap.Freeze();

        _framesInWindow++;
        var elapsed = _fpsWindow.Elapsed.TotalSeconds;
        if (elapsed >= 1.0)
        {
            _lastMeasuredFps = _framesInWindow / elapsed;
            _framesInWindow = 0;
            _fpsWindow.Restart();
        }

        Dispatcher.BeginInvoke(() =>
        {
            CameraImage.Source = bitmap;
            FpsText.Text = $"FPS: {_lastMeasuredFps:F1}";
            LatencyText.Text = $"Detection: {result.TotalMilliseconds:F1} ms";
            HandCountText.Text = $"Hands: {result.Hands.Count}";
            NoHandOverlayText.Visibility = result.Hands.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
        });
    }

    private static readonly (int A, int B)[] HandConnections =
    {
        (0, 1), (1, 2), (2, 3), (3, 4),       // thumb
        (0, 5), (5, 6), (6, 7), (7, 8),       // index
        (5, 9), (9, 10), (10, 11), (11, 12),  // middle
        (9, 13), (13, 14), (14, 15), (15, 16), // ring
        (13, 17), (17, 18), (18, 19), (19, 20), // pinky
        (0, 17),                               // palm base
    };

    private static void DrawOverlay(Mat frame, HandTrackingResult result)
    {
        foreach (var hand in result.Hands)
        {
            var box = hand.BoundingBox;
            Cv2.Rectangle(
                frame, new CvPoint(box.X1, box.Y1), new CvPoint(box.X2, box.Y2),
                Scalar.FromRgb(0, 200, 0), thickness: 2);

            foreach (var (a, b) in HandConnections)
            {
                var pa = hand.Landmarks[a];
                var pb = hand.Landmarks[b];
                Cv2.Line(
                    frame, new CvPoint(pa.X, pa.Y), new CvPoint(pb.X, pb.Y),
                    Scalar.FromRgb(0, 200, 0), thickness: 1, lineType: LineTypes.AntiAlias);
            }

            foreach (var (x, y, _) in hand.Landmarks)
            {
                Cv2.Circle(frame, new CvPoint(x, y), 3, Scalar.FromRgb(255, 80, 0), thickness: -1);
            }
        }
    }

    private void ShowFatalStatus(string message)
    {
        StatusText.Text = "Faulted";
        CameraUnavailableText.Text = message;
        CameraUnavailableText.Visibility = Visibility.Visible;
        StartButton.IsEnabled = true;
        StopButton.IsEnabled = false;
    }

    private void Window_Closing(object sender, CancelEventArgs e) => StopCamera();
}
