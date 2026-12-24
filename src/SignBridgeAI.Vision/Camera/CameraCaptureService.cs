using System;
using System.Threading;
using System.Threading.Tasks;
using OpenCvSharp;

namespace SignBridgeAI.Vision.Camera;

/// <summary>
/// Raised for each frame the camera produces. The <see cref="Mat"/> is a single buffer
/// reused and overwritten by the capture loop on every subsequent frame, so a handler
/// must finish reading it synchronously before returning, or call <see cref="Mat.Clone"/>
/// if it needs to keep the data past the end of the event invocation.
/// </summary>
public sealed class FrameReadyEventArgs(Mat frame, int frameIndex, TimeSpan captureTimestamp) : EventArgs
{
    public Mat Frame { get; } = frame;
    public int FrameIndex { get; } = frameIndex;
    public TimeSpan CaptureTimestamp { get; } = captureTimestamp;
}

public enum CameraState
{
    Stopped,
    Starting,
    Running,
    Faulted,
}

public sealed class CameraUnavailableException(string message, Exception? inner = null)
    : Exception(message, inner);

/// <summary>
/// Owns a webcam device via OpenCvSharp's <see cref="VideoCapture"/> and pumps frames
/// on a dedicated background thread so camera I/O never blocks the UI thread.
/// </summary>
public sealed class CameraCaptureService : IDisposable
{
    private readonly int _deviceIndex;
    private readonly object _stateLock = new();

    private VideoCapture? _capture;
    private Thread? _captureThread;
    private CancellationTokenSource? _cts;
    private volatile CameraState _state = CameraState.Stopped;
    private int _frameIndex;

    public CameraCaptureService(int deviceIndex = 0)
    {
        _deviceIndex = deviceIndex;
    }

    public CameraState State => _state;

    /// <summary>Raised on the capture thread, not the UI thread — subscribers must marshal to the UI thread themselves.</summary>
    public event EventHandler<FrameReadyEventArgs>? FrameReady;

    public event EventHandler<Exception>? CaptureFaulted;

    public void Start()
    {
        lock (_stateLock)
        {
            if (_state is CameraState.Running or CameraState.Starting)
            {
                return;
            }

            _state = CameraState.Starting;
            _frameIndex = 0;

            VideoCapture capture;
            try
            {
                capture = new VideoCapture(_deviceIndex, VideoCaptureAPIs.ANY);
            }
            catch (Exception ex)
            {
                _state = CameraState.Faulted;
                throw new CameraUnavailableException(
                    $"Failed to construct a VideoCapture for device index {_deviceIndex}.", ex);
            }

            if (!capture.IsOpened())
            {
                capture.Dispose();
                _state = CameraState.Faulted;
                throw new CameraUnavailableException(
                    $"Camera device {_deviceIndex} could not be opened. It may not exist, " +
                    "may be in use by another application, or access may have been denied.");
            }

            _capture = capture;
            _cts = new CancellationTokenSource();
            var token = _cts.Token; // captured by value: a concurrent Stop() must not race the thread's first read of _cts
            _captureThread = new Thread(() => CaptureLoop(token))
            {
                IsBackground = true,
                Name = "SignBridgeAI.CameraCapture",
            };
            _state = CameraState.Running;
            _captureThread.Start();
        }
    }

    public void Stop()
    {
        CancellationTokenSource? cts;
        Thread? thread;

        lock (_stateLock)
        {
            if (_state is CameraState.Stopped)
            {
                return;
            }

            cts = _cts;
            thread = _captureThread;
            _cts = null;
            _captureThread = null;
        }

        cts?.Cancel();
        // Join outside the lock: the capture loop below takes no lock itself, so this cannot deadlock,
        // and callers must not invoke Stop() from within a FrameReady handler on the capture thread.
        thread?.Join(TimeSpan.FromSeconds(2));
        cts?.Dispose();

        lock (_stateLock)
        {
            _capture?.Dispose();
            _capture = null;
            _state = CameraState.Stopped;
        }
    }

    private void CaptureLoop(CancellationToken token)
    {
        using var frame = new Mat();
        var sw = System.Diagnostics.Stopwatch.StartNew();

        try
        {
            while (!token.IsCancellationRequested)
            {
                var capture = _capture;
                if (capture is null)
                {
                    break;
                }

                bool read;
                try
                {
                    read = capture.Read(frame);
                }
                catch (Exception ex)
                {
                    _state = CameraState.Faulted;
                    CaptureFaulted?.Invoke(this, ex);
                    return;
                }

                if (!read || frame.Empty())
                {
                    // A transient empty read (device hiccup) is not fatal by itself; only
                    // repeated failure to open the device is treated as CameraUnavailable.
                    continue;
                }

                var index = Interlocked.Increment(ref _frameIndex) - 1;
                FrameReady?.Invoke(this, new FrameReadyEventArgs(frame, index, sw.Elapsed));
            }
        }
        finally
        {
            _state = token.IsCancellationRequested ? CameraState.Stopped : _state;
        }
    }

    public void Dispose()
    {
        Stop();
    }
}
