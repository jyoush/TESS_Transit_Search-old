using System.Globalization;
using ExoSystem.Core;

internal static class Photometry
{
    private readonly record struct Cadence(double Time, double Flux, double Error, int Sector);

    public static void Report(string path, IEnumerable<Orbit> orbits)
    {
        using var reader = File.ReadLines(path).GetEnumerator();
        if (!reader.MoveNext() || reader.Current != "time,flux,flux_err,sector")
            throw new InvalidDataException("Expected light-curve columns: time,flux,flux_err,sector (BJD_TDB).");

        var cadences = new List<Cadence>();
        while (reader.MoveNext())
        {
            var values = reader.Current.Split(',');
            if (values.Length != 4 || !Number(values[0], out var time) || !Number(values[1], out var flux)
                || !Number(values[2], out var error) || error <= 0
                || !int.TryParse(values[3], NumberStyles.Integer, CultureInfo.InvariantCulture, out var sector))
                throw new InvalidDataException($"Invalid light-curve row {cadences.Count + 2}.");
            cadences.Add(new(time, flux, error, sector));
        }
        if (cadences.Count == 0)
            throw new InvalidDataException("The light curve contains no cadences.");

        var sectors = cadences.ToLookup(cadence => cadence.Sector);
        Console.WriteLine("Observed local flux contrast at predicted transits (ppm; not a validation test)");
        foreach (var orbit in orbits)
        {
            Console.WriteLine($"{orbit.Planet.Id} [{orbit.Planet.Status}]");
            if (orbit.Planet.TransitDuration is not { Unit: "h", Value: > 0 } duration)
            {
                Console.WriteLine("  no transit duration");
                continue;
            }
            var halfDuration = duration.Value / 48;
            var baselineLimit = Math.Min(4 * halfDuration, orbit.PeriodDays / 2);
            foreach (var sector in sectors.OrderBy(sector => sector.Key))
            {
                var inside = new WeightedMean();
                var outside = new WeightedMean();
                foreach (var cadence in sector)
                {
                    var offset = Math.Abs(Math.IEEERemainder(cadence.Time - orbit.EpochBjdTdb, orbit.PeriodDays));
                    if (offset <= halfDuration)
                        inside.Add(cadence);
                    else if (offset >= 2 * halfDuration && offset < baselineLimit)
                        outside.Add(cadence);
                }
                if (inside.Count == 0 || outside.Count == 0)
                    Console.WriteLine($"  sector {sector.Key}: insufficient transit or baseline coverage");
                else
                    Console.WriteLine($"  sector {sector.Key}: {(outside.Mean - inside.Mean) * 1e6:F1} ppm "
                        + $"({inside.Count} in / {outside.Count} baseline cadences)");
            }
        }
    }

    private static bool Number(string value, out double number) =>
        double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out number) && double.IsFinite(number);

    private struct WeightedMean
    {
        private double weightedSum;
        private double weights;
        public int Count { get; private set; }
        public readonly double Mean => weightedSum / weights;

        public void Add(Cadence cadence)
        {
            var weight = 1 / (cadence.Error * cadence.Error);
            weightedSum += cadence.Flux * weight;
            weights += weight;
            Count++;
        }
    }
}
