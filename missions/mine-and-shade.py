# Mine matching asteroids with beam-corridor checks, then park in shade.
rock_kind = str(args.get("rock_kind", "Bone"))
max_cuts = int(args.get("max_cuts", 2))
r = fly(
    harvest(
        kind=rock_kind,
        stock=1000,
        yields={"Lampblack": 800, "Inkstone": 50},
        max_cuts=max_cuts,
        cut_s=15,
    ),
    shade(),
    wait(seconds=15, reason="hold_in_shade", until="timer_elapsed"),
    requires={"modules": ["Cutting Laser"]},
)
if not r.done:
    raise RuntimeError(f"{r.reason}: {r.text}")
