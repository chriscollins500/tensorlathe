namespace ModelFormatConverter;

internal readonly record struct WorkSlice(int Device, int Start, int Count);

internal static class WorkPartition
{
    internal static WorkSlice[] Allocate(int count, IReadOnlyList<double> rates, int minimum = 32768)
    {
        var active = rates.Select((rate, device) => (Rate: rate, Device: device))
            .Where(lane => lane.Rate > 0 && double.IsFinite(lane.Rate))
            .OrderByDescending(lane => lane.Rate).ThenBy(lane => lane.Device).ToList();
        if (active.Count == 0 || count == 0) return [];
        double total = active.Sum(lane => lane.Rate);
        while (active.Count > 1 && count * active[^1].Rate / total < minimum)
        {
            total -= active[^1].Rate;
            active.RemoveAt(active.Count - 1);
        }
        int start = 0;
        double earlier = 0;
        var result = new WorkSlice[active.Count];
        for (int i = 0; i < active.Count; i++)
        {
            var (rate, device) = active[i];
            earlier += rate;
            int end = i == result.Length - 1 ? count : (int)(count * (earlier / total) / 64) * 64;
            result[i] = new WorkSlice(device, start, end - start);
            start = end;
        }
        return result;
    }
}
