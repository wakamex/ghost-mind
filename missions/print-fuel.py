# Print two batches of D-Fuel into the hold on the onboard printer.
printer = str(args.get("printer", "Emergency Printer"))
runs = int(args.get("runs", 5))
r = fly(
    craft(module=printer, recipe_id=300, runs=runs),
    craft(module=printer, recipe_id=300, runs=runs),
)
if not r.done:
    raise RuntimeError(f"{r.reason}: {r.text}")
