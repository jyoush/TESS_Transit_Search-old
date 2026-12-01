using System.Globalization;
using System.Text.Json;
using ExoSystem.Core;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

const string usage = """
    Usage: ExoSystem.Console <command> [--system PATH]
      summary
      positions --time BJD_TDB
      transits --from BJD_TDB --to BJD_TDB
      check --lightcurve PATH
    """;

if (args.Length == 0 || args is ["--help"] or ["-h"])
{
    Console.WriteLine(usage);
    return 0;
}

try
{
    string[] expected = args[0] switch
    {
        "summary" => Array.Empty<string>(),
        "positions" => ["--time"],
        "transits" => ["--from", "--to"],
        "check" => ["--lightcurve"],
        _ => throw new ArgumentException($"Unknown command: {args[0]}.")
    };
    var options = new Dictionary<string, string>(StringComparer.Ordinal);
    for (var index = 1; index < args.Length; index += 2)
    {
        var key = args[index];
        if (index + 1 == args.Length || (key != "--system" && !expected.Contains(key))
            || !options.TryAdd(key, args[index + 1]))
            throw new ArgumentException($"Invalid or repeated option: {key}.");
    }
    foreach (var key in expected)
    {
        if (!options.ContainsKey(key))
            throw new ArgumentException($"Missing {key}.");
    }

    var system = SystemDefinition.Load(options.GetValueOrDefault("--system",
        Path.Combine(AppContext.BaseDirectory, "system.json")));
    var orbits = system.Planets.Select(planet => new Orbit(system.Star, planet)).ToArray();
    switch (args[0])
    {
        case "summary":
            Console.WriteLine($"{system.Star.Name} (TIC {system.Star.Tic}, TOI {system.Star.Toi})");
            Console.WriteLine($"Star: {system.Star.Mass.Value:F3} M_sun, {system.Star.Radius.Value:F3} R_sun"
                + (system.Star.EffectiveTemperature is { } teff ? $", {teff.Value:F0} K" : ""));
            foreach (var orbit in orbits)
                Console.WriteLine($"{orbit.Planet.Id} [{orbit.Planet.Status}]: P={orbit.PeriodDays:F6} d, "
                    + $"a={orbit.SemimajorAxisAu:F5} AU, i={orbit.InclinationDegrees:F2} deg, e={orbit.Eccentricity:F4}");
            break;
        case "positions":
            var time = Number(options["--time"]);
            Console.WriteLine($"BJD_TDB {time:F8} | star-centered AU (+Z toward observer)");
            foreach (var orbit in orbits)
            {
                var p = orbit.PositionAt(time);
                Console.WriteLine($"{orbit.Planet.Id} [{orbit.Planet.Status}] x={p.X:F8} y={p.Y:F8} z={p.Z:F8}");
            }
            break;
        case "transits":
            var from = Number(options["--from"]);
            var to = Number(options["--to"]);
            Console.WriteLine("Predicted mid-transits (BJD_TDB; linear ephemerides)");
            var transits = orbits.SelectMany(orbit => orbit.Transits(from, to))
                .OrderBy(transit => transit.MidpointBjdTdb);
            foreach (var transit in transits)
                Console.WriteLine($"{transit.MidpointBjdTdb:F8}  {transit.Planet.Id} [{transit.Planet.Status}]");
            break;
        case "check":
            Photometry.Report(options["--lightcurve"], orbits);
            break;
    }
    return 0;
}
catch (Exception error) when (error is ArgumentException or IOException or InvalidDataException or JsonException
    or UnauthorizedAccessException or OverflowException)
{
    Console.Error.WriteLine(error.Message);
    return 1;
}

static double Number(string value) =>
    double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out var number)
        && double.IsFinite(number) ? number : throw new ArgumentException($"Expected a finite number: {value}.");
