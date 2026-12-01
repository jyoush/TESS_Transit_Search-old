using System.Text.Json;

namespace ExoSystem.Core;

public sealed record Uncertainty(double Minus, double Plus);

public sealed record Measurement(double Value, string Unit, string Source, string Status,
    Uncertainty? Uncertainty, string? TimeStandard = null, string? Frame = null);

public sealed record StarDefinition(
    string Name, long Tic, int Toi, string Status, string Source, Measurement Mass, Measurement Radius,
    Measurement? EffectiveTemperature, Measurement? RightAscension, Measurement? Declination,
    Measurement? Distance);

public sealed record PlanetDefinition(
    string Id, string Name, string? Toi, string Status, string Source, Measurement Period,
    Measurement TransitEpoch, Measurement? TransitDuration, Measurement? TransitDepth,
    Measurement? RadiusRatio, Measurement? ImpactParameter, Measurement? ScaledSemimajorAxis,
    Measurement? Radius, Measurement? Eccentricity, Measurement? ArgumentOfPeriapsis,
    Measurement? AscendingNode);

public sealed record SystemDefinition(int SchemaVersion, string TimeStandard,
    StarDefinition Star, IReadOnlyList<PlanetDefinition> Planets)
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web);

    public static SystemDefinition Load(string path)
    {
        using var stream = File.OpenRead(path);
        return Load(stream);
    }

    public static SystemDefinition Load(Stream stream)
    {
        var system = JsonSerializer.Deserialize<SystemDefinition>(stream, JsonOptions)
            ?? throw new InvalidDataException("Empty system definition.");
        if (system.SchemaVersion != 1 || system.TimeStandard != "BJD_TDB")
            throw new InvalidDataException("Expected schema version 1 in BJD_TDB.");
        if (system.Star is null || system.Planets is null || system.Planets.Count == 0)
            throw new InvalidDataException("The system must contain a star and at least one planet.");
        if (system.Planets.Any(planet => planet is null || string.IsNullOrWhiteSpace(planet.Id))
            || system.Planets.Select(planet => planet.Id).Distinct().Count() != system.Planets.Count)
            throw new InvalidDataException("Each planet must have a unique nonempty ID.");
        return system;
    }
}
