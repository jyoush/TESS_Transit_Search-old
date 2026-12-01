namespace ExoSystem.Core;

public readonly record struct PositionAu(double X, double Y, double Z);

public readonly record struct Transit(PlanetDefinition Planet, long Cycle, double MidpointBjdTdb);

public sealed class Orbit
{
    private const double SolarRadiusAu = 695700.0 / 149597870.7;
    private readonly double argumentOfPeriapsis;
    private readonly double ascendingNode;
    private readonly double inclination;
    private readonly double meanAnomalyAtTransit;

    public PlanetDefinition Planet { get; }
    public double PeriodDays { get; }
    public double EpochBjdTdb { get; }
    public double SemimajorAxisAu { get; }
    public double InclinationDegrees => inclination * 180 / Math.PI;
    public double Eccentricity { get; }

    public Orbit(StarDefinition star, PlanetDefinition planet)
    {
        Planet = planet;
        var mass = Read(star.Mass, "M_sun", "stellar mass");
        var radius = Read(star.Radius, "R_sun", "stellar radius");
        PeriodDays = Read(planet.Period, "d", "period");
        EpochBjdTdb = Read(planet.TransitEpoch, "d", "transit epoch");
        if (mass <= 0 || radius <= 0 || PeriodDays <= 0 || planet.TransitEpoch.TimeStandard != "BJD_TDB")
            throw new InvalidDataException("Expected positive mass, radius and period, and a BJD_TDB epoch.");

        SemimajorAxisAu = Math.Cbrt(mass * Math.Pow(PeriodDays / 365.25, 2));
        Eccentricity = ReadOptional(planet.Eccentricity, "dimensionless", "eccentricity", 0);
        if (Eccentricity is < 0 or >= 1)
            throw new InvalidDataException("Eccentricity must be between zero (inclusive) and one.");
        argumentOfPeriapsis = Radians(planet.ArgumentOfPeriapsis, "argument of periapsis");
        ascendingNode = Radians(planet.AscendingNode, "ascending node");

        var impact = ReadOptional(planet.ImpactParameter, "dimensionless", "impact parameter", 0);
        var scaledAxis = ReadOptional(planet.ScaledSemimajorAxis, "dimensionless", "a/R*",
            SemimajorAxisAu / (radius * SolarRadiusAu));
        var rAtConjunctionOverA = (1 - Eccentricity * Eccentricity)
            / (1 + Eccentricity * Math.Sin(argumentOfPeriapsis));
        var cosInclination = impact / (scaledAxis * rAtConjunctionOverA);
        if (scaledAxis <= 0 || cosInclination is < 0 or > 1)
            throw new InvalidDataException("Impact parameter is incompatible with the modeled radius at transit.");
        inclination = Math.Acos(cosInclination);

        // Inferior conjunction for a near-edge-on orbit (observer on +Z).
        var trueAtTransit = Math.PI / 2 - argumentOfPeriapsis;
        var eccentricAtTransit = Math.Atan2(Math.Sqrt(1 - Eccentricity * Eccentricity) * Math.Sin(trueAtTransit),
            Eccentricity + Math.Cos(trueAtTransit));
        meanAnomalyAtTransit = eccentricAtTransit - Eccentricity * Math.Sin(eccentricAtTransit);
    }

    public PositionAu PositionAt(double bjdTdb)
    {
        if (!double.IsFinite(bjdTdb))
            throw new ArgumentOutOfRangeException(nameof(bjdTdb));
        var phaseDays = Math.IEEERemainder(bjdTdb - EpochBjdTdb, PeriodDays);
        var mean = Math.IEEERemainder(meanAnomalyAtTransit + Math.Tau * phaseDays / PeriodDays, Math.Tau);
        var anomaly = Eccentricity == 0 ? mean : EccentricAnomaly(mean);
        var x = SemimajorAxisAu * (Math.Cos(anomaly) - Eccentricity);
        var y = SemimajorAxisAu * Math.Sqrt(1 - Eccentricity * Eccentricity) * Math.Sin(anomaly);

        var u = x * Math.Cos(argumentOfPeriapsis) - y * Math.Sin(argumentOfPeriapsis);
        var v = x * Math.Sin(argumentOfPeriapsis) + y * Math.Cos(argumentOfPeriapsis);
        var sky = v * Math.Cos(inclination);
        return new(u * Math.Cos(ascendingNode) - sky * Math.Sin(ascendingNode),
                   u * Math.Sin(ascendingNode) + sky * Math.Cos(ascendingNode),
                   v * Math.Sin(inclination));
    }

    public IEnumerable<Transit> Transits(double fromBjdTdb, double toBjdTdb)
    {
        if (!double.IsFinite(fromBjdTdb) || !double.IsFinite(toBjdTdb) || fromBjdTdb > toBjdTdb)
            throw new ArgumentException("Expected finite transit bounds with from <= to.");
        var first = checked((long)Math.Floor((fromBjdTdb - EpochBjdTdb) / PeriodDays));
        var last = checked((long)Math.Ceiling((toBjdTdb - EpochBjdTdb) / PeriodDays));
        for (var cycle = first; ; cycle++)
        {
            var time = EpochBjdTdb + cycle * PeriodDays;
            if (time >= fromBjdTdb && time <= toBjdTdb)
                yield return new(Planet, cycle, time);
            if (cycle == last)
                yield break;
        }
    }

    private double EccentricAnomaly(double mean)
    {
        var low = -Math.PI;
        var high = Math.PI;
        for (var i = 0; i < 54; i++)
        {
            var mid = (low + high) / 2;
            if (mid - Eccentricity * Math.Sin(mid) < mean)
                low = mid;
            else
                high = mid;
        }
        return (low + high) / 2;
    }

    private static double Read(Measurement? measurement, string unit, string name) =>
        measurement is not null && measurement.Unit == unit && double.IsFinite(measurement.Value)
            ? measurement.Value : throw new InvalidDataException($"Expected {name} in {unit}.");

    private static double ReadOptional(Measurement? measurement, string unit, string name, double fallback) =>
        measurement is null ? fallback : Read(measurement, unit, name);

    private static double Radians(Measurement? measurement, string name) =>
        Math.IEEERemainder(ReadOptional(measurement, "deg", name, 0), 360) * Math.PI / 180;
}
