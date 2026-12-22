using System.Runtime.InteropServices;
using System.Security.Cryptography;
using ModelFormatConverter;

internal static class TileReuseTests
{
    internal static void Run()
    {
        using var backend = new CastBackend(DevicePreference.Cpu, new ResourcePreferences(CpuThreads: 1));
        using var other = new CastBackend(DevicePreference.Cpu, null);
        var tiles = backend.Tiles;
        const int count = 131073; // Cross the tuner boundary and leave a one-value tail.
        var input = tiles.Input(count * 4);
        var spare = tiles.Spare(count * 4);
        var output = tiles.Output(count * 2);
        Require(input != spare && spare != output && input != output, "Overlapping in-flight tiles");
        Require(input != other.Tiles.Input(1) && output != other.Tiles.Output(1) &&
                spare != other.Tiles.Spare(1), "Transfer tile shared across jobs");
        Require(input == tiles.Input(1) && spare == tiles.Spare(1) && output == tiles.Output(1),
            "Small tensors lost the existing buffers");
        Reject(() => tiles.Input(-1));
        Reject(() => tiles.Spare(TransferTiles.MaximumInputBytes + 1));
        Reject(() => tiles.Output(TransferTiles.MaximumInputBytes / 2 + 1));

        // Poison unused lanes, including the final partial tile. Stale NaNs
        // must neither fail this valid cast nor appear in its evidence.
        Check(input, count, "F32", "F16");
        Check(spare, 65, "F64", "BF16");
        Check(input, 321, "F32", "BF16");
        Check(spare, 1, "F64", "F16");
        Array.Fill(input, (byte)0xff);
        try
        {
            var error = new ErrorMeasure();
            backend.Apply(input, 4, output, 2, "F32", "F16", "invalid", ref error);
            throw new InvalidOperationException("Accepted nonfinite data inside the live input span");
        }
        catch (ConversionException ex) when (ex.Message.Contains("invalid", StringComparison.Ordinal)) { }
        Check(input, 63, "F32", "F16");
        CheckHashing();

        void Check(byte[] source, int elements, string dtype, string target)
        {
            Array.Fill(source, (byte)0xff);
            Array.Fill(output, (byte)0x5a);
            int read = elements * BinaryInput.Width(dtype);
            int write = elements * 2;
            var bytes = source.AsSpan(0, read);
            for (int i = 0; i < elements; i++)
            {
                double x = i == 0 ? -0d : (i % 19 - 8) / 17d;
                if (dtype == "F32") MemoryMarshal.Cast<byte, float>(bytes)[i] = (float)x;
                else MemoryMarshal.Cast<byte, double>(bytes)[i] = x;
            }
            var expected = new byte[write];
            var reference = new ErrorMeasure();
            var measured = new ErrorMeasure();
            Quantization.CastScalar(bytes, expected, dtype, target, "expected", ref reference);
            backend.Apply(source, read, tiles.Output(write), write, dtype, target, "reused", ref measured);
            Require(output.AsSpan(0, write).SequenceEqual(expected) &&
                    output.AsSpan(write).IndexOfAnyExcept((byte)0x5a) < 0 &&
                    source.AsSpan(read).IndexOfAnyExcept((byte)0xff) < 0, "Stale or overwritten tile bytes");
            Require(reference.Count == measured.Count && reference.RelativeRmse == measured.RelativeRmse &&
                    Quantization.ExactCast(bytes, output.AsSpan(0, write), dtype, target) == (elements == 1),
                "Stale cast evidence");
        }
    }

    private static void CheckHashing()
    {
        var random = new FixtureSequence(0x54_4c_31);
        foreach (int length in new[] { 0, 1, 2, 257, 258, 513, 8191, 32769 })
        {
            byte[] data = new byte[length];
            random.NextBytes(data);
            string expected = Convert.ToHexStringLower(SHA256.HashData(data));
            foreach (bool prefetch in new[] { false, true })
            {
                using var stream = new ShortReader(data);
                var counts = new List<int>();
                string actual = ConversionEngine.HashStream(stream, new byte[257], CancellationToken.None,
                    counts.Add, prefetch ? new byte[257] : null);
                Require(actual == expected && counts.Sum() == length && counts.SequenceEqual(stream.Chunks) &&
                        stream.Idle && stream.Calls == counts.Count + 1,
                    $"Incorrect SHA-256 or progress for {length} bytes, prefetch={prefetch}");
            }
        }

        var failure = new IOException("Injected second read failure");
        using var broken = new ShortReader(new byte[512], call =>
        {
            if (call == 2) throw failure;
        });
        try
        {
            ConversionEngine.HashStream(broken, new byte[257], CancellationToken.None, spare: new byte[257]);
            throw new InvalidOperationException("Lost the read failure");
        }
        catch (IOException e) when (e == failure) { }
        Require(broken.Idle && broken.Calls == 2, "Reader retried after a failed prefetch");
        CheckPendingRead(cancel: true);
        CheckPendingRead(cancel: false);
    }

    private static void CheckPendingRead(bool cancel)
    {
        var timeout = TimeSpan.FromSeconds(5);
        using var entered = new ManualResetEventSlim();
        using var signaled = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var stop = new CancellationTokenSource();
        var failure = new InvalidOperationException("Injected progress failure");
        using var stream = new ShortReader(new byte[512], call =>
        {
            if (call != 2) return;
            entered.Set();
            Require(release.Wait(timeout), "Timed out awaiting the release of the second read");
        });

        // Keep the second read blocked as the callback cancels or throws.
        // Run the caller outside the pool to leave a worker for prefetch.
        var hashing = Task.Factory.StartNew<Exception?>(() =>
        {
            try
            {
                ConversionEngine.HashStream(stream, new byte[257], stop.Token, _ =>
                {
                    Require(entered.Wait(timeout), "Second read did not overlap the first callback");
                    if (cancel) stop.Cancel();
                    signaled.Set();
                    if (!cancel) throw failure;
                }, new byte[257]);
                return null;
            }
            catch (Exception e)
            {
                Require(stream.Idle, "Returned while a reader could still modify its buffer");
                return e;
            }
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        bool interrupted, returnedEarly;
        try
        {
            interrupted = signaled.Wait(timeout);
            returnedEarly = interrupted && hashing.Wait(TimeSpan.FromMilliseconds(100));
        }
        finally { release.Set(); }
        var error = hashing.WaitAsync(timeout).GetAwaiter().GetResult();
        Require(interrupted && !returnedEarly && stream.Idle && stream.Calls == 2, "Prefetch was not drained once");
        Require(cancel ? error is OperationCanceledException canceled && canceled.CancellationToken == stop.Token : error == failure,
            "Lost the original cancellation token or progress exception");
    }

    private sealed class ShortReader : MemoryStream
    {
        private readonly byte[] _bytes;
        private readonly Action<int>? _before;
        private int _active;
        internal int Calls { get; private set; }
        internal List<int> Chunks { get; } = [];
        internal bool Idle => Volatile.Read(ref _active) == 0;

        internal ShortReader(byte[] bytes, Action<int>? before = null) : base(bytes, writable: false)
        {
            _bytes = bytes;
            _before = before;
        }

        public override int Read(byte[] buffer, int offset, int count) => Read(buffer.AsSpan(offset, count));

        public override int Read(Span<byte> destination)
        {
            Require(Interlocked.Exchange(ref _active, 1) == 0, "Concurrent reads against a sequential stream");
            try
            {
                ReadOnlySpan<int> schedule = [1, 3, 129, 2, 257, 7, 233, 64];
                int size = Math.Min(destination.Length, schedule[Calls++ % schedule.Length]);
                _before?.Invoke(Calls);
                int n = Math.Min(size, _bytes.Length - (int)Position);
                _bytes.AsSpan((int)Position, n).CopyTo(destination);
                Position += n;
                if (n != 0) Chunks.Add(n);
                return n;
            }
            finally { Volatile.Write(ref _active, 0); }
        }
    }

    private static void Reject(Action get)
    {
        try { get(); }
        catch (ArgumentOutOfRangeException) { return; }
        throw new InvalidOperationException("Accepted an invalid tile size");
    }

    private static void Require(bool valid, string message)
    {
        if (!valid) throw new InvalidOperationException(message);
    }
}
