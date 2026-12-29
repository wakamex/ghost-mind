# Print a batch of Thermal Salves on an onboard Emergency Printer.
runs = int(args.get("runs", 2))
r = fly(
    craft(module="Emergency Printer", recipe_id=121, runs=runs),
    requires={"modules": ["Emergency Printer"]},
)
if not r.done:
    raise RuntimeError(f"{r.reason}: {r.text}")
