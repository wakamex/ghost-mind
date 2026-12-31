# Fly into the anti-sun shadow behind the nearest asteroid and hold.
wait_s = int(args.get("wait_s", 30))
r = fly(
    flight(to="object", target={"category": "Asteroid"}, shade=True),
    wait(seconds=wait_s, reason="hold_in_shade", until="timer_elapsed"),
)
if not r.done:
    stuck(f"{r.reason}: {r.text}")
