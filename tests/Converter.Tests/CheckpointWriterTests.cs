using System.Security.Cryptography;
using ModelFormatConverter;

internal static class CheckpointWriterTests
{
    private static void Check(bool ok, string message)
    {
        if (!ok) throw new InvalidOperationException(message);
    }

    private static string Reference(byte[] bytes, int count) =>
        Convert.ToHexStringLower(SHA256.HashData(bytes.AsSpan(0, count)));

    internal static void Run(string root)
    {
        var data = new byte[4 * 1024 * 1024 + 513];
        new FixtureSequence(0x315448).NextBytes(data);
        Check(Reference(data, data.Length) == "c28f04be3ae9a312209952f898caa5dd073be076b7d2e955c5b8cfbd5c82de49",
            "The checkpoint writer test vector changed.");
        using var file = new FileStream(Path.Combine(root, "checkpoint-writer.tmp"),
            FileMode.CreateNew, FileAccess.ReadWrite, FileShare.Read, 1, FileOptions.DeleteOnClose | FileOptions.RandomAccess);
        void Append(int start, int end) => RandomAccess.Write(file.SafeFileHandle, data.AsSpan(start, end - start), start);
        const int header = 103, middle = 271;
        var prefix = Reference(data, header);
        var mid = Reference(data, middle);
        var expected = Reference(data, data.Length);
        foreach (bool overlap in new[] { false, true })
        {
            file.SetLength(0);
            var saved = new List<string>();
            using var writer = new CheckpointWriter(file, overlap, CancellationToken.None);
            Append(0, header);
            writer.Commit(header, false, saved.Add);
            Check(saved.SequenceEqual([prefix]), "Missing initial checkpoint before encoding");
            Append(header, middle);
            writer.Commit(middle, false, saved.Add);
            Append(middle, data.Length);
            writer.Commit(data.Length, false, saved.Add);
            // An empty final tensor still commits its own progress.
            writer.Commit(data.Length, true, saved.Add);
            Check(writer.Complete() == expected && saved.SequenceEqual([prefix, mid, expected, expected]),
                  "Out-of-order, lost or contaminated checkpoint");
        }

        // A failed journal replacement must not let the final report through.
        // Append a suffix while the previous commit is deliberately blocked.
        using var started = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var error = new IOException("injected journal failure");
        string journal = prefix;
        using (var failing = new CheckpointWriter(file, true, CancellationToken.None))
        {
            failing.Resume(header, journal);
            file.SetLength(header);
            Append(header, middle);
            failing.Commit(middle, false, digest =>
            {
                Check(digest == mid, "Readback exceeded the submitted prefix");
                started.Set();
                Check(release.Wait(TimeSpan.FromSeconds(10)), "Commit did not overlap");
                throw error;
            });
            try
            {
                Check(started.Wait(TimeSpan.FromSeconds(10)), "No worker started");
                Append(middle, data.Length);
            }
            finally { release.Set(); }
            try
            {
                failing.Commit(data.Length, true, digest => journal = digest);
                throw new InvalidOperationException("Worker failure did not propagate");
            }
            catch (IOException exception) when (ReferenceEquals(exception, error)) { }
            Check(journal == prefix, "Published after a failed interval");
        }
        using (var invalid = new CheckpointWriter(file, true, CancellationToken.None))
        {
            RandomAccess.Write(file.SafeFileHandle, new byte[] { (byte)(data[header - 1] ^ 1) }, header - 1);
            try
            {
                invalid.Resume(header, journal);
                throw new InvalidOperationException("Accepted a modified prefix");
            }
            catch (ConversionException ex) when (ex.Message.Contains("integrity", StringComparison.Ordinal)) { }
            Check(file.Length == data.Length, "Unverified suffix truncated");
            Append(0, header);
        }
        using (var recovery = new CheckpointWriter(file, true, CancellationToken.None))
        {
            recovery.Resume(header, journal);
            file.SetLength(header);
            Append(header, data.Length);
            recovery.Commit(data.Length, true, digest => journal = digest);
            Check(journal == expected && recovery.Complete() == expected, "Resumed hash differs from one-shot hash");
        }
        using var stop = new CancellationTokenSource();
        using var canceled = new CheckpointWriter(file, true, stop.Token);
        canceled.Resume(middle, mid);
        stop.Cancel();
        try
        {
            canceled.Commit(data.Length, true, _ => throw new InvalidOperationException("Published canceled work"));
            throw new InvalidOperationException("Ignored cancellation");
        }
        catch (OperationCanceledException ex) when (ex.CancellationToken == stop.Token) { }
    }
}
