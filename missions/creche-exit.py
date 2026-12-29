# Merge with Keeper Assemblies, fit a Leap and boosters, refuel, and fly out of the Creche.
r = fly(creche_exit())
if not r.done:
    raise RuntimeError(f"{r.reason}: {r.text}")
