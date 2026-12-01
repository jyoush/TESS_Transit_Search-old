using System.Text;
using ExoSystem.Core;

namespace ExoSystem.Tests;

public class OrbitTests
{
    private readonly SystemDefinition system = SystemDefinition.Load(
        Path.Combine(AppContext.BaseDirectory, "system.json"));

    [Fact]
    public void LoadsTheCommittedSystemWithProvenance()
    {
        Assert.Equal(164767175, system.Star.Tic);
        Assert.Equal(3, system.Planets.Count);
        Assert.Equal(new[] { "confirmed", "confirmed", "candidate" }, system.Planets.Select(p => p.Status));
        var candidate = system.Planets[2];
        Assert.Equal("BJD_TDB", candidate.TransitEpoch.TimeStandard);
        Assert.NotNull(candidate.Period.Uncertainty);
        Assert.Equal("assumed", candidate.Eccentricity!.Status);
        Assert.Contains("fit.json", candidate.Source);
    }

    [Fact]
    public void UnsupportedSchemaIsRejected()
    {
        using var stream = new MemoryStream(Encoding.UTF8.GetBytes("""{"schemaVersion":2}"""));
        Assert.Throws<InvalidDataException>(() => SystemDefinition.Load(stream));
    }

    [Fact]
    public void CircularOrbitHasConstantRadiusAndExpectedTransitGeometry()
    {
        var planet = system.Planets[2] with { Eccentricity = null };
        var orbit = new Orbit(system.Star, planet);
        Assert.InRange(orbit.SemimajorAxisAu, 0.0614, 0.0616);
        Assert.Equal(0, orbit.Eccentricity);
        var atTransit = orbit.PositionAt(orbit.EpochBjdTdb);
        Assert.True(atTransit.Z > 0);
        var expectedCosine = planet.ImpactParameter!.Value / planet.ScaledSemimajorAxis!.Value;
        Assert.Equal(expectedCosine, atTransit.Y / orbit.SemimajorAxisAu, 12);
        Assert.Equal(0, atTransit.X, 12);
        var quarter = orbit.PositionAt(orbit.EpochBjdTdb + orbit.PeriodDays / 4);
        Assert.Equal(-orbit.SemimajorAxisAu, quarter.X, 9);
        Assert.Equal(0, quarter.Z, 9);
    }

    [Fact]
    public void EccentricOrbitAnchorsEpochAtInferiorConjunction()
    {
        var planet = system.Planets[0];
        planet = planet with
        {
            Eccentricity = planet.Eccentricity! with { Value = 0.8 },
            ArgumentOfPeriapsis = planet.ArgumentOfPeriapsis! with { Value = 90 },
            AscendingNode = planet.AscendingNode! with { Value = 90 },
            ImpactParameter = planet.ImpactParameter! with { Value = 0 },
        };
        var orbit = new Orbit(system.Star, planet);
        var periapsis = orbit.PositionAt(orbit.EpochBjdTdb);
        Assert.Equal(0.2 * orbit.SemimajorAxisAu, periapsis.Z, 12);
        var apoapsis = orbit.PositionAt(orbit.EpochBjdTdb + orbit.PeriodDays / 2);
        Assert.Equal(-1.8 * orbit.SemimajorAxisAu, apoapsis.Z, 10);
    }

    [Fact]
    public void TransitBoundsIncludeExactCyclesOnBothSidesOfEpoch()
    {
        var orbit = new Orbit(system.Star, system.Planets[1]);
        var before = orbit.EpochBjdTdb - orbit.PeriodDays;
        var after = orbit.EpochBjdTdb + orbit.PeriodDays;
        var transits = orbit.Transits(before, after).ToArray();
        Assert.Equal(new long[] { -1, 0, 1 }, transits.Select(transit => transit.Cycle));
        Assert.Equal(before, transits[0].MidpointBjdTdb);
        Assert.Equal(after, transits[^1].MidpointBjdTdb);
        Assert.Empty(orbit.Transits(orbit.EpochBjdTdb + 0.5, orbit.EpochBjdTdb + 1));
        Assert.Throws<ArgumentException>(() => orbit.Transits(after, before).ToArray());
    }
}
