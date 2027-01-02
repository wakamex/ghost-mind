# Missions

A mission is a list of steps, such as "travel to the nearest asteroid's shade, then wait". This page covers the file format, planning, signing, private packs and stacking, and how the larger steps behave. [Safety](safety.md) covers what the ship refuses and when it escapes, and [the daemon](daemon.md) flies missions unattended.

## Format

A mission is either a Python script (`.py`) executed by `gmind run` in its own embedded [monty](https://github.com/pydantic/monty) interpreter process beside the daemon, or a JSON step list (`.json`) for simple declarative sequences.

Example Python mission script (`missions/nearest-asteroid-shade.py`):

```python
wait_s = int(args.get("wait_s", 30))
r = fly(
    flight(to="object", target={"category": "Asteroid"}, shade=True),
    wait(seconds=wait_s),
)
if not r.done:
    raise RuntimeError(f"{r.reason}: {r.text}")
```

The same mission as a declarative JSON mission (`missions/nearest-asteroid-shade.json`):

```json
{
  "format": 1,
  "steps": [
    {"do": "flight", "to": "object", "target": {"category": "Asteroid"}, "shade": true},
    {"do": "wait", "seconds": 30}
  ]
}
```

Scripts have host bindings (`fly`, `see`, `sleep`, `args`, `progress`, `stuck`, and `safe_point`) plus one builder function per step kind listed by `gmind steps`. `progress` takes a dict of name -> number or nothing, e.g. `progress({"engines": 3})` or `progress(engines=3)`. Every `fly(...)` call carries a unique `order_id`, is stored in `daemon_state.json` before its first step, survives daemon restarts and swaps without flying a step twice, and returns a `Trip` with `state` (`"done"`, `"failed"`, or `"refused"`), `done`, `reason` (a comparable code such as `"nothing_to_harvest"`, `"hold_full"`, `"low_fuel"`, `"missing_right"`, or `"ship_claimed"`), `text`, `step`, and `order_id`.

Attacking a player requires passing `--allow attack-player` to `gmind run` (and an owner grant when running remotely with `--ship NAME`). Plain-text `.gmind` files, written `allow` blocks, `params`, mission-level `repeat`, and `if_below_kg` have been removed and are refused with a migration error.

Requirements such as `"requires": {"modules": ["Cutting Laser"], "min_salves": 5, "min_fuel": 300}` (or `fly(..., requires={...})` in Python) are checked against the ship before step 1 runs.

### When raiders come

`max_death_chance` (default `0.10`) is the chance of being destroyed above which the ship leaves raiders, as it leaves players. Lower means earlier. `on_escape` decides what it does then:

```python
def away(ctx):
    return {"action": "default", "to": "home", "go_on": True}

trip = fly(harvest(kind="Spar"), max_death_chance=0.02, on_escape=away)
```

- `"default"` leaves it to ghost-mind when to get away, and `"stop"` ends the order at once, so that the script decides what comes next.
- `to` is where the escape casts first: `"home"`, the `home_point` under `[fuel]` in `overlay.toml`, or a point `[x, y, z]`, in the system where the ship is and at least 2,500 km away. When that cast is refused or fails, or without `to`, the ship goes [where ghost-mind would take it](safety.md).
- With `"go_on": True` the order goes on with its work once the ship is safe. Without it, or with `"go_on": False`, the order ends then as `displaced by escape`, and the script decides. Other steps than a `harvest` or an `extract` go on from where the ship is.
- A `harvest` or an `extract` that goes on first waits until the raiders have left the place where it was interrupted, if `on_escape` has returned `"go_on": True` or a `to` that counts. It waits where the escape has ended, also after a Leap of a few kilometers, or from more than 3,000 km away it first casts to 2,500 km from the place, to see whether they are still there. Then an `extract` always goes back to the place. A `harvest` does when the place is beyond its `search_range_m` or 3,000 km away, and otherwise looks for rocks from where it is. The ship flies back from up to 100 km away, and casts from farther. It waits for up to `"wait_s"` seconds (default 600) until no raider with a gun is within `"clear_m"` meters of the place (default 100000), also when the ship could get away from them again. Raiders farther off keep it waiting only while the chance that they destroy it at its work there is above `max_death_chance`. So a rule that leaves raiders who are more than 100 km away needs a larger `"clear_m"`. A step goes on like this at most `"max_returns"` times (default 3), however far the ship was from the place. After that, or when the raiders stay longer, the order ends with the reason `in_danger`, and the script decides.
- An escape makes no stop on its way, so `to` is left out when it is a hidden base, or home while a player who is no friend was in view in the last 10 minutes. The ship then goes where ghost-mind would take it. `"may_reveal": True` beside `to` accepts that somebody learns of the place, and the ship casts there all the same.

`to` and `go_on` count only for an escape from raiders, not from players or heat. Players who are in view but no threat do not matter. ghost-mind asks `on_escape` again at every look, and the last `to`, `go_on`, `wait_s`, `clear_m` and `max_returns` that it returned hold until the escape ends, also when its rule no longer matches because the ship has Leapt away. `"stay"` and `"stop"` end that.

For a rule of its own, `on_escape` can return `"escape"` before any raider attacks. An order that leaves that early goes on afterwards, also without `go_on`, unless the ship is attacked before it is gone. With a player in view it ends, unless `on_escape` has returned `to` or `go_on` for this escape. `"go_on": False` ends it in any case. `ctx["raiders"]` tells what ghost-mind reckons:

```python
def away(ctx):
    raiders = ctx["raiders"]
    near = [ship for ship in raiders["ships"] if (ship["distance_m"] or 0) < 60000]
    if near and raiders["death_chance_if_it_stays"] > 0.05:
        return {"action": "escape", "to": "home"}
    return "default"
```

- `death_chance_if_it_leaves` is the chance, from `0.0` to `1.0`, that the raiders in view destroy the ship if all of them open fire now and it leaves now. `max_death_chance` is compared with it.
- `death_chance_if_it_stays` is the same chance if the ship first goes on with its work for `raider_outlook_s` (default 180 seconds) and leaves only then. Both are `0.0` without raiders who could hit it.
- `ships` lists every ship of the game in view with its `type_name` and its `distance_m` in meters, which is `None` when the game does not tell it. `count` is their number.

### Checking a mission

Check, explain, or hash a mission offline before connecting to the game, syntax-check a Python script, list every supported step kind, or export a JSON Schema for editor validation:

```bash
gmind lint --strict missions/nearest-asteroid-shade.py
gmind lint --strict missions/nearest-asteroid-shade.json
gmind explain missions/nearest-asteroid-shade.json
gmind hash missions/nearest-asteroid-shade.json
gmind steps
gmind steps --schema > gmind-mission.schema.json
```

`lint` refuses unknown step kinds, unknown fields, non-ASCII or Unicode bidirectional override characters, and legacy removed fields (`allow`, `params`, `repeat`). It also refuses a raw `call` that steers the ship, such as `fly_to` or `set_throttle`: only a [`flight`](#flights) does that. With `--strict`, it also rejects hardcoded ball or module IDs, raw `call` steps, and risk-override fields. A `kite_drill` with `"pilot": NUMBER` targets one player by `pilot_id` (cannot stand beside `spar` or raider kinds), is flagged as an elevated action by `lint` and `explain`, and requires `--allow attack-player` (and the `attack-player` grant over comms). It refuses a `kite_drill` field that the drill's other fields leave unused, such as a `move_up_m` without `hop_trigger_m` or `min_range_m`, and warns of a step that works with what is around the ship, such as a `kite_drill`, a `loot_nearby` or a flight to a type, right after a `wreck_round` or `extract` that ends at its `return_to`, as that step then starts at `return_to`.

## Running scripts beside the daemon

Start `gmind daemon run` once per ship, then run scripts or JSON step lists beside it in their own process:

```bash
gmind run missions/nearest-asteroid-shade.py wait_s=45
gmind run missions/nearest-asteroid-shade.py --next
gmind run missions/nearest-asteroid-shade.py --replace
gmind run missions/nearest-asteroid-shade.py --ship wingman wait_s=30
```

The first hull-moving `fly(...)` claims the ship until the script ends; another script is refused (`ship_claimed`), queued (`--next`), or replaces the holder (`--replace`). Machine-only steps (`craft`, `finish_orders`, `refine`) need no claim and run beside an active flight. With `--ship NAME`, the Python script still runs on your local machine and only typed orders cross comms under the owner's `[[shares]]` grants.

Coordinator-driven missions support periodic check-ins (`check_in_every_s`, default 120 s; `stuck_after_check_ins`, default 3 flat check-ins) and cooperative switching via `switch_order`. Both JSON missions and `fly(..., switch_wait_s=...)` accept an optional finite positive `switch_wait_s` (default 300 s) bounding how long a mission has to reach a safe stopping point after a switch is requested. Python scripts can call `safe_point()` (or `safe_point(order_id)`) to mark explicit pause boundaries; `safe_point()` returns `True` when a coordinator switch is waiting so the script can pause there instead of waiting for the next step boundary or `switch_wait_s`. A switch never interrupts a Leap or cast, skips between-step boundaries where the ship cannot safely park or leave overheating sun, secures the ship within a bounded timeout, and ends the order with `reason: "paused"`, the 0-based resume `step`, and one `decision/mission_paused` record.

## Local overlay and planning

Manage your private local overlay (`~/.config/gmind/overlay.toml` on Linux, `~/Library/Application Support/gmind/overlay.toml` on macOS, `%LOCALAPPDATA%\gmind\overlay.toml` on Windows) without hand-editing TOML, then preview (or diff) what a JSON mission will do against live space telemetry without claiming a writer lease or moving the ship:

```bash
gmind overlay init
gmind overlay show
gmind overlay add-avoid --name "Hostile Camp" --x 12000 --y 0 --z 0 --radius 25000
gmind plan missions/nearest-asteroid-shade.json --out run.plan.json
gmind plan missions/seek-shade.json --diff run.plan.json
```

When `gmind status` reports `Preflight: SAFE` without a warning and the plan shows the asteroid and the shade point that you expect, fly it:

```bash
gmind run run.plan.json
```

`gmind run` then flies exactly what the plan has shown. It refuses when the plan or your overlay has been changed since, or when the ship is another one, has taken damage or is more than 5 km from where it was. `gmind plan` rejects missions that end sunlit with no certified shade or dock cover, that collect more than the hold has room for, or that need more Thermal Salves than are aboard, and `gmind run` checks this again for a plan.

`gmind run` takes a mission file as well. It finds each target when it comes to the step, so it can fly a mission whose later targets show only after a flight or a cast. For such a mission `gmind run --dry-run FILE` tells what each step would do from here, marks those that it cannot tell yet as `unseen`, and counts the casts.

`gmind run` claims the character's writer lease, flies the missions under continuous threat and heat monitoring until all are done, and gives the lease back. It lists the steps that are done. When a mission had to be given up, it says at which step and why, and ends with an error.

## Signatures

Optionally sign and verify tribe missions offline with post-quantum hybrid `mldsa44-ed25519` keys (finalized [FIPS 204](https://csrc.nist.gov/pubs/fips/204/final) ML-DSA-44 + [RFC 8032](https://www.rfc-editor.org/rfc/rfc8032) Ed25519, both halves required to verify, against a local `roster.toml` with no online certificate authority):

```bash
gmind keygen --name FleetLead --role fc --out ~/.config/gmind/officer.key.json | gmind roster add --from-file -
gmind roster list
gmind sign missions/nearest-asteroid-shade.json --key ~/.config/gmind/officer.key.json --out shade.signed.json
gmind verify shade.signed.json
gmind verify - < message.txt
gmind diff old.json new.json
```

Signatures prove authorship only; they never bypass strict lint, your local `overlay.toml`, or `ghost-world` safety checks.

## Private mission packs

Keep private tribe missions, personal routes, and overlays outside the public `ghost-mind` repository by importing a pack into your per-user missions directory (`~/.config/gmind/missions` on Linux, `~/Library/Application Support/gmind/missions` on macOS, `%LOCALAPPDATA%\gmind\missions` on Windows; override with `GMIND_MISSIONS_DIR`):

```bash
gmind pack import tribe-missions.zip
gmind pack import git@github.com:your-org/private-missions.git
gmind pack import /path/to/local-missions
gmind pack list
gmind pack list --dir tribe-missions.zip
```

`gmind pack import` rejects zip-slip path traversal, strips a single wrapper folder (such as GitHub's "Download ZIP" root directory), updates an already-imported git pack with `git pull --ff-only` using your existing git/SSH credentials, and prints strict lint plus officer signature status for every mission. Once imported, you can reference missions by short name (`<pack>/<mission>` or unique `<mission>`) in `explain`, `lint`, `plan`, `run`, `verify`, and `stack add`:

```bash
gmind explain tribe-missions/my-mission
gmind plan tribe-missions/my-mission --out run.plan.json
gmind run run.plan.json
```

A member of your tribe can also send you a single mission as a message. It [waits until you accept it](comms.md#missions-from-your-tribe), and then stands under `received/`.

## Stacking

`explain`, `plan` and `run` take several missions at once, the most urgent first, so that a batch of prints goes on beside a flight without a mission file that splices the two:

```bash
gmind explain missions/nearest-asteroid-shade.json missions/seek-shade.json
gmind plan missions/nearest-asteroid-shade.json missions/seek-shade.json --out run.plan.json
gmind run run.plan.json
```

The first mission is `P1` and goes before `P2`, and safety is `P0` and goes before all.

A `stack.toml` lists missions with a priority and parameters of their own. The daemon flies the missions of one, and takes up a change of it within a second, also in the middle of a long step. Only the mission that the step belongs to changes after it:

```bash
gmind stack add stack.toml missions/nearest-asteroid-shade.json
gmind stack add stack.toml missions/seek-shade.json
gmind stack list stack.toml
gmind stack remove stack.toml "Print Fuel"
```

`stack add` puts a mission where it belongs. One that flies the ship takes the place of the one that flies now, and one that only works the printers and refineries joins the others and runs beside it. The missions that stay go on where they were, and those that the daemon is done with go off the list. `stack list` shows what each one does and what the daemon still has to do of it. Both print JSON with `--json`, for a program that launches missions, and two programs that change the stack at the same time wait for each other. With `--priority` you order the missions yourself: 1 is the most urgent, and the others stay as they are. A mission that the daemon has done gets a new id when you add it again, because the daemon flies each id only once.

To fly one step by hand while the daemon runs, give `stack add` the step instead of a file, as in `gmind stack add stack.toml --priority 1 --step creche_exit`: a line of a plain-text mission or a JSON step object, and more than one `--step` for a sequence. The daemon flies it as soon as the step under way is done and before every mission with a larger number, and `gmind daemon status` shows how it ended. A `kite_drill` under way does not hold the ship that long: it ends at its next look, within a second while it fires, once a mission that needs the ship is put on the stack. What is added this way next takes its place.

One mission at a time has the ship: the one with the smallest number, until the last of its steps that needs the ship is done, also while it waits, prints or charges up in between. The ones after it only work the printers and refineries meanwhile, so give a mission that prints for a long time before it flies a larger number than one that can fly now. A mission of nothing but `craft`, `finish_orders`, `wait`, `recharge`, `refuel` and `use` never takes the ship. The printers and refineries go on also while a step of another mission is under way: ghost-mind collects each job when it is done and starts the next one. The game's client holds an order to fly back until one to a machine is answered, which takes seconds, so none goes out from the turn for a Leap until the ship has coasted down, during an escape, or once something has attacked the ship. An order that the game refuses during a step is tried again every 30 seconds, and only a refusal between two steps counts as a failed attempt. A `wreck_round` that repeats also stays on the stack beside the others and flies when it is due, as [below](#wreck-rounds). When two missions contend for the writer lease, hull, printer/refinery machine, capacitor, or material, the higher priority wins, and `explain` and `plan` say who waits for whom.

`gmind run stack.toml` flies the same list without the daemon, in the same way, until no mission is left. A change of the file counts within a second here too, a mission that joins has to pass the same checks as those that were there at the start, and the report also names the missions that came and went meanwhile. `gmind explain stack.toml` and `gmind plan stack.toml` show beforehand what it will do.

## Rest with the power off

With its main power off a ship burns no fuel. A `wait` with `"power_off": true` has the daemon switch the power off once the ship is at rest, and keep it off:

```bash
gmind stack add stack.toml --step '{"do": "wait", "seconds": 172800, "reason": "fuel", "until": "fuel_arrives", "power_off": true}'
```

The daemon goes on watching, also after a restart of it or of the game. It judges those around as if the ship had its power, so that it leaves a stronger player on sight as always. It brings the power back before an escape, as long as armed raiders attack the ship or are near enough for a fight, before a mission that needs the ship or works its machines, and when the wait ends or you take it off the stack with `gmind stack remove`. After an escape or another mission it switches the power off again if the wait is still on the stack. A ship that has to get into shade, because a mission failed in the sun or its shade is gone, flies there before its power goes off. What a mission [requires](#format) is checked with the power on, before its wait begins. Meanwhile it prints, refines and repairs nothing of its own accord, and fetches no fuel materials. What a trip after the wait lacks in fuel is printed once the wait has ended. Power that goes off without such a wait, as by a tripped breaker, comes back as always. The log, and with it everybody who [sees your ship](comms.md#show-your-ship), has a `power_off` decision with `on_purpose`. `gmind run` without the daemon waits with the power as it is.

## Out of the Creche

A new ship wakes up inside a Creche, with one Section and no Leap. To fly straight outside the enclosing structure under sublight without outfitting, run a flight `to` the `outside` (`{"do": "flight", "to": "outside"}`), which powers the ship on, undocks if needed, finds the known exit or derives a point outside the enclosing collision hull, and routes out through the detour hook when configured.

To outfit on the way out, `missions/creche-exit.py` runs `creche_exit`:

```bash
gmind run missions/creche-exit.py
```

The step turns on the ship's power, logs each stage as it goes (`enter`, `start`, `outfit`, `assembly`, `merge`, `loot`, `fitted`, `fuel`, `leave`, `out`), and merges the ship with the Keeper's Assemblies (three at most) and empties nearby Cargo Containers until it has a Thruster, a Leap and Leap Boosters. By default, if no mergeable Keeper Assembly yields a Leap within the bounded search, the step fits whatever it collected and flies out under sublight so the ship does not stay trapped inside; pass `require_leap` (`{"do": "creche_exit", "require_leap": true}`) to fail instead when a part is missing, `no_outfit` (`"outfit": false`) to skip outfitting, or `take_all` (`"take_all": true`) to merge all reachable Keeper Assemblies until the ship is at a size or load limit (boosters and Headlights go into the hold meanwhile to make room outside, and the Headlights stay there), empty every reachable Cargo Container, fit as many Leaps and boosters as interior cells and Leap link ports allow, and carry the rest out in cargo. To collect specific modules instead, pass `collect` (`{"do": "creche_exit", "collect": {"Leap": 2, "Thruster": "all"}}`): it merges and loots until every requested count is aboard or a game limit is reached (32 Sections, 200 modules, or the exterior module limit from the game), then refuels and flies out. When the exterior module limit blocks `collect`, the step removes no module aboard by itself unless its type name is listed in `may_drop` (`"may_drop": ["Headlight", "Docking Clamp"]`), and instead reports `would_drop` with the modules that would have to go. In `collect` mode the result includes `collected`, `aboard`, `left` (each uncollected Assembly with its reason so the next trip can fetch it), `would_drop`, and `limit_reached`. Nothing is ever cut off inside a Creche. Without `collect`, `creche_exit` behaves as before. On the way out the ship fills up at a Fueling Dock when its tank is less than half full, which takes minutes; pass `"refuel": false` when the fuel aboard is enough for what comes next.

The way through Creche 01 comes with ghost-mind, and an entry in your overlay (`[creches."TYPE"]`) goes before it. When a detour hook is configured, `creche_exit` and a flight outside ask the hook once for the full path to the final exit point and cache static collision surroundings across legs. In any other creche with no overlay plan, the step derives an exit point outside the enclosing structure's collision bounding box (and falls back to tutorial Locator Beacons if no detour hook is set and beacons are marked).

The mission ends in open space, where nobody looks after the ship any more: check the temperature with `gmind status`, and fly into shade if the sun heats it.

## Harvest

To fill in a `harvest` step, look up which asteroids carry the ore you want, and what it refines into, on the [chemistry page](https://ghost.waka.mx/chemistry/) or in [chemistry.json](https://ghost.waka.mx/chemistry.json), which holds the same data for scripts and agents. Name the asteroid type in the step, and let `yields` say how much one unit of each ore counts toward `stock`: `yields="Lampblack:863,Inkstone:49"` counts the kg of Carbon they refine into. Cuttable wrecks such as `Salvageable Wreckage` (group `Cuttable Container Debris`) are also cut with `harvest` (yielding `Debris`) rather than looted with `loot_nearby` or picked up whole with `take_nearby`. A cut lasts `cut_s` seconds on rock: when the beam has bored through, it moves across the asteroid until it hits rock again, and later cuts start at that point. On the straight way to an asteroid the lasers are lit as soon as they reach it, while the ship still brakes; with `light_early=false` they stay dark until it has stopped. After each cut the ship takes the loose pieces of the ores that `yields` names aboard one after the other, the biggest first, because the game reels in one at a time, and counts only what the hold has gained. It leaves every other ore, so list a by-product you want as well, with worth 0 if it should not count toward `stock`. The step leaves an asteroid only when no aim at it hits, when a whole cut brought nothing you asked for, when the ship finds no way to it, when another ship does not leave the line of its beam, or when other players are too close to it. With `min_pieces_per_min` it also leaves an asteroid whose last minute of cutting gave fewer pieces than that, and when only such asteroids are left, it ends as done with what it has, with `only_slow_rocks_left` as its `reason`. While the lasers cut, it already chooses the asteroid it goes to next and logs it as `next_rock`. With less fuel in the tanks than `min_fuel_kg` it flies to no other asteroid and ends as done too, with the reason `low_fuel`, so that the mission goes on to its way home. The game lists only what the ship has a clear line to, so when the asteroids it wants are no longer listed, the ship flies back to where it last saw them; one that is not listed from there either is gone. It ends early when no hold has room for another unit, and gives the reason as `hold_full`.

## Printing

A `craft` step takes out what the printer has made, or waits for the job it is still working on, then starts its recipe and collects the result. With `fit` at the end of its line it also fits what it made into the ship, which needs the `ship` scope; without a place for it, or when the generator cannot feed it, that stays in the hold. `keep="Platinoids,Salts"` names materials that the job must not use up: each input then takes the material aboard that is enough for the most runs, without those and without one that another input takes, and when nothing is left for an input, the step fails before the job starts. A printer takes one job at a time, and the game limits the runs of each, so a step with more runs than that goes on in the next job until all of them are made. `missions/print-fuel.py` prints two batches of D-Fuel:

```bash
gmind pair --scopes observe,nav,cargo,ship,industry
gmind run missions/print-fuel.py
gmind run missions/print-fuel.py printer=Printer runs=3
```

`printer` is the name of the machine, `Emergency Printer` unless you say otherwise. The fuel goes into the hold, and the ship stays where it is. When materials run out or the hold is full, the mission ends with the game's reason, and a batch that did not fit waits in the printer.

## Cutting a ship

`cut_ship` locks a target ship, aims at it, and holds beam weapons on it until a piece breaks off, the target is destroyed, or hull reaches `least_hull`:

`{"do": "cut_ship", "target": {"assembly": "Parked Hull"}, "until": "piece", "least_hull": 0.25}`

- Fields: `target` (required: `{"assembly": ...}`, `{"ship_item_id": ...}`, type, category, or ball id), `until` (required: `"piece"` or `"destroyed"`), `weapons` (optional list of module targets; when omitted or empty, holds all beam weapons that have a charge and can fire at the same time), `least_hull` (optional hull fraction in `0.0..=1.0`, defaults to `0.05` when `until` is `"piece"`), `allow_piloted` (optional bool, default `false`), and `allow_friend` (optional bool, default `false`).
- With `until: "piece"`, the step stops as soon as any new ship or piece appears in view and names it with its owner and distance. If the target hull is already at or below `least_hull` before the first shot, the step refuses without firing. With `until: "destroyed"`, it stops when the target is gone or its wreck appears.
- With `least_hull`, the step stops once the target hull fraction reaches or falls below `least_hull` and reports that no piece came off. As hull approaches `least_hull`, burst length is derived from the damage rate measured so far (half the estimated remaining time to the floor, bounded by `poll_interval`).
- Every held trigger (`stop_weapon`) is released on every exit path, including cancellation and daemon shutdown.
- Refusals are reported in plain words: own shield up, the target's shield up, no charge, no energy, the beam overheated (the step waits for overheat to clear before resuming), another ship on the line of fire, or the beam ending on something else than the target (`get_beam_state` `hit_ball_id`).
- Over relays, `cut_ship` requires the `other-ships` right and the `observe`, `nav`, `ship`, and `combat` scopes. It refuses a target with a pilot aboard or one whose owner or pilot is marked as a friend in the overlay unless `allow_piloted` or `allow_friend` is explicitly `true`.

## Displacement Shield

`shield up` raises the ship's Displacement Shield, and `shield down` lowers it, in JSON `{"do": "shield", "up": true}`. The next step begins once the ship shows it: behind the shield it cannot move, repair itself or cast, and it can again once the shield has dropped. So a mission for a ship that rests behind its shield begins with `shield down` and ends with `shield up`:

```
shield down
wreck_round
shield up
```

- The shield is up 8 to 21 s after the order and has dropped after at most 11 s. It cannot go up again until some 66 s after it was lowered, which `shield up` waits for.
- It comes down only when nobody around could harm the ship before it got away: while somebody attacks or locks it, while raiders in view are dangerous, while a player is there who would win a fight or could hit the ship on its way, the mission waits, and the `held` record in the log says why.
- Missions control the Displacement Shield explicitly with `{"do": "shield", "up": true}` / `{"do": "shield", "up": false}` steps and optional `"shield_on_failure": true` on the mission header (or `fly(..., shield_on_failure=True)` in a script, requiring the `shield` right over comms). The daemon has no automatic idle-shielding rule; legacy `shield_at_rest` in `overlay.toml` is accepted for backwards compatibility and ignored. When a mission ends with a trailing `shield` (`up: true`) while the shield is still on cooldown, the daemon completes the mission immediately (`shield_pending_raise: true`) and raises the shield once cooldown expires unless a new mission starts first.
- A flight to a `dock` with `connect: true` docks only at a connector. An Assembly can also have a Docking Module, which is fine for its hold, but the game merges nothing that is docked there. So use `connect: true` with `stay: true` before a `merge_section`.
- On the way to another ship, also to dock there, the ship flies round others that are parked close by, leaves one right beside it before anything else, and stops on another side of its target where one stands in its place. It flies on when it only brushes against one of them, up to four times; after that, or when it hits something else, the step ends with `way_blocked` and names what it hit.
- `install_exterior` takes an optional `spot` object (`section_id`, `level`, `x`, `y`, and optional `rotation` / `quarter_turns` in `0..=3`) that must match one of the spots returned by `list_exterior_spots`, prefers the facing of an already-fitted online module of the same type when `facing` is omitted, links to a free online port when held back for a missing link, and fails with the game's `offline_reason` if the installed module stays held offline (note: each `Leap` module provides two `Leap Booster` output ports, so more than two plain boosters require another `Leap` or `Leap Twin Boosters`). `uninstall` accepts either `type` or `module_id` (or both to verify the module type before uninstalling) so exact exterior swaps can run through strict lint and shared missions.

## Flights

`flight` is the only step that flies the ship to a place on its Leaps and engines. `to` names the kind of place, and each kind takes only its own fields:

| `to` | Fields | Where the ship goes |
|---|---|---|
| `point` | `point`, `system`, `gap`, `leap`, `economy` | A coordinate, round the walls of what stands near |
| `object` | `target`, `system`, `gap` or `until`, `shade`, `leap`, `economy` | An object that the game lists, or the shade behind it |
| `shade` | `radius`, `clearance` | The nearest shade that the ship knows of |
| `outside` | `system`, `gap` | Out of the structure that encloses the ship |
| `dock` | `target`, `take`, `stay`, `connect` | A station or assembly, to dock there |
| `home` | `system_id` or `system_name`, `point`, `refuel`, `shade` | Home, by casts and gates from any system |

The older steps `travel`, `route`, `shade`, `dock` and `go_home` are refused, and the message writes out the flight that does the same. Only the mission files that `[fuel]` in `overlay.toml` names (`home_mission`, `electrolysis_mission`, `combustible_mission`) may still hold them, because they stay on the ship through updates; they fly as that same flight. A mission with such steps that is still in `stack.toml` after an update holds up no other: one that has ended stays ended, one under way goes on, and one that has not begun is refused.

A `system` (name or `solar_system_id`) on a flight or on the whole mission says which solar system the place is in; the ship refuses the flight before it moves when it is in another one.

Whether the ship Leaps a stretch or flies it on its engines comes from what each way would cost it now: the time, with turning, charging and braking, the fuel, the charge and the heat. A way that would overheat the ship loses against one that does not. `economy` says how much fuel and charge count against time, from 0 (only time counts) to 1 (time does not count). By default it is a third, which suits farming. The log has both reckonings in a `leap_or_engines` decision, and after each Leap a `leap_flown` decision with the time reckoned (`reckoned_s`) and the time taken (`real_s`), both until the ship had slowed down to `end_mps`, where that leg was over.

`until` ends a flight to an object where the ship can do what it came for, in place of a `gap`: `loot` within 2,300 m of it, `take` within 2,400 m, and `hand_over` within 2,400 m of a friend's ship, to put a can beside it. It does not go with `shade` or `leap`. To loot or take, the ship may still coast when the flight ends, but comes to rest within that distance.

## Travel, casts and jumps

- A flight to a ship that the game lists, right before a `kite_drill`, is over as soon as no Leap drives our ship and the other is 500 m or more inside the drill's `max_range_m`, 43 km when unset. On the engines it goes no nearer than that, or than its `gap` where that is farther. The log gets a `travel_in_drill_reach` decision where it ended after its Leap.
- An unarmed `kite_drill` (`"unarmed": true`) may name one empty, resting ship of our own or of a friend (`"ship": "Hull Name"` in JSON, or `ship="Hull Name"` in plain text) instead of `types`, to fly its `moves` round a ship that is always there without firing. The parser, linter and runner refuse `ship` without `unarmed: true` or alongside `types`, `spar`, `loot_kills`, `kills_wanted` or `target_ball_id`, and no weapon order ever leaves the ship (nothing fires, loads, switches a gun on or loots). The drill picks the single ship in view with that exact name whose owner is our character or a friend by the overlay or tribe, with nobody aboard and at rest, and ends if none or several match, or if the ship belongs to a stranger, has a pilot or moves. It stays at least 1 km from the ship however `moves` is written, and lint refuses a `keep` below 1.5 km. Because it fires nothing, the mission needs only the flying scopes (`observe`, `nav`, `ship`) and no `fire` right on a shared ship; a `leave` line in `moves` ends the drill cleanly without triggering an escape from the named ship, while normal safety escapes still apply to any real danger. `drill_summary` reports `min_distance_m`, `max_distance_m`, `mean_cross_mps` and `within_20pct_s` for the flight.
- A Leap pushes the ship along its nose, so long travel and escapes first turn the ship toward the target, then hold one Leap and let it go in time to coast the rest. A ship that is to pass close by a wreck or a gate brakes with a second, short Leap back when that gets it there sooner. It does so only when it sees nothing within some 900 m of its line, from there to well behind that place, and when it keeps the charge that an escape needs. While it turns round it drifts up to 800 m off that line, and without the second Leap it would coast up to 10 km past the place. Right before a Leap starts, the ship looks along its nose as far as the leg goes, at most 50 km. On a longer leg it goes on looking while it flies, and lets the Leap go in time to stop 2 km before whatever shows up. When something is in the way, a ship that is to pass close by a wreck or a gate first tries the lines past its other sides. If those are blocked too, or for any other target, it turns to the free direction nearest to the one it wanted and Leaps there, or the game flies it around. A flight refuses a point more than 2,000 km away at once, before the ship moves, and says how far it is and to cast closer first: on the engines such a way can take days. It does not cast there by itself. It also fails the step when it ends short of its target, as when the game finds no way around something. Every step that goes to a far object Leaps most of the way. A flight to an object with `shade: true` goes to the shaded side of its object, and when the object is in the way, the Leap passes it at 1 km. A `wreck_round` casts to any lookout, wreck or `return_to` farther than `cast_over_m` (370 km by default).
- A flight to `shade` goes to the nearest shade that the ship knows of: behind a body within 300 km, or where the local atlas remembers some within 2,000 km. It leaves out shade beside players whom the ship would have to leave, and places in an avoid zone. When it finds no way to one, or the ship stands in the sun there after all, it goes on to the next. It fails when none is left, except in sunlight too weak to heat the ship. `radius` limits how far it looks, and `clearance` (60 m by default) says how far behind the body the ship stops. A plan shows where the step would go from where the ship is now, but it looks again when its turn comes.
- A cast takes about 160 kg of fuel at any distance, so a `cast` to a point less than 12 km away is flown instead. A cast home goes [by an empty place first](safety.md#other-players) when a stranger could follow it. With `"refuel": true` the ship loads fuel from the hold right after the landing, while the game holds it still for some 5 s. Before the cast it fills its tank only when that does not cover this cast, a second one and an escape. When something is in the way and would break the cast, the ship lands 20 or 50 km beside the point it goes to, if the way there is clear, and flies the rest by Leap. When no such way is clear and the obstacle is beside the ship, it first flies aside by Leap, twice at most, and casts from there. To a point more than 15 million km away it does so at once, because from beside the obstacle the ways to all places near that point are the same. It casts to open space instead, which takes the fuel of one more cast, when it has no Leap or no free way, when the sun would get it too hot on the way, when it is in danger, or when the cast is still blocked after two flights. When the obstacle is farther away, the step fails with `cast destination unreachable` before it takes any fuel. Some obstacles show only once a cast is plotted, so the ship plots each way before it takes it for clear. The game aims a cast from where the ship is as it plots it, so a ship that still coasts first slows down to 200 m/s, and turns for its cast meanwhile. The cast leaves from where the ship has come to rest by then, up to 500 m from where it plotted the cast, or a few km when an escape casts at speed. So about a second before the charge ends the ship checks the way from there too, and breaks the cast off when something is in it. A cast that breaks on its way, but less than 370 km from its goal, has arrived as well, because a Leap covers the rest sooner than another cast. When the goal is a `point`, the ship flies there. A cast that breaks farther off fails the step. A cast that our own Locus (a module that catches casts landing near it) catches has arrived: the game sets the ship down about 5 km in front of the ship that carries the Locus, however exact the aim was. Someone else's Locus may be a trap, so a cast that one catches ends the mission with `caught by a Locus that is not ours`. The game does not say whose it was, and ghost-mind goes by the nearest ship.
- A `cast` takes along whoever is right beside the ship: with a cast plotted, the game counted in a ship at rest that was 26 or 45 m away, hull to hull, and left out one at 73 m. So no cast starts within 2.5 km of a ship that somebody else flies, friend or stranger, unless `along` names it. The ship first gets away from that one, by a Leap of some 12 km or, when it cannot Leap, at its normal speed. It does so twice at most, and then the step fails and says who is how near. When the sun would get the ship too hot on the way, the step fails at once. When somebody comes that near while the cast charges, the ship breaks it off, which gives the fuel back, and gets away as well. A hull that nobody flies matters only when it would come along: the payload that the game quotes for the cast then weighs more than the ship alone, and the ship gets at least 500 m away from it in the same way. Only an escape goes at once, whoever is near. A pilot who wants more than 2.5 km says so with `min_cast_clearance_m` in `overlay.toml`.
- A `cast` takes somebody along when `along` names them, by the name of their pilot or of their ship: `cast point 1 2 3 along="Example Pilot"`, or `"along": ["Example Pilot"]` in JSON, for each of them. It goes only with exactly these: it refuses when one of them is not within 500 m, when somebody else is within 2.5 km, when an empty hull would come along too, or when the game does not count their weight in, because they are too far away. The game weighs them a few seconds after the plot, so the ship waits up to 6 s for that before it commits the cast, which nobody can take back once its charge is over. With several of them, the weight shows only that at least one is counted in, so let each come to rest within 25 m of the ship. It goes straight to its goal or not at all, also over a few km, because a flight aside would leave them behind. When one of them is not there after the landing, the step fails and says so.
- `rename_ship "NAME"` gives the ship another name, of at most 20 characters, which the programs of everybody near find in `list_ships`. A person does not see it on the screen, because the label of a ship that somebody flies shows its pilot's name. So a passenger can fly close to the ship that takes it along, tell that ship's program by its name that it is in place, stay there through the cast, and take its old name again:

  ```python
  fly(
      flight(to="object", target={"assembly": "Example Ship"}, gap=30),
      rename_ship(name="READY TO GO"),
      wait(seconds=180),
      rename_ship(name="Old Name"),
  )
  ```

  The game lists another ship only from near, and once did not from 20 km away. From farther off, begin with a flight to a point beside it. Both pilots have to be friends for ghost-mind, by their tribe or [by the overlay](safety.md), because it otherwise leaves when another player's ship comes that near.
- A `duo_cast` coordinates a two-ship cast to the same destination (`gate_to`, `point`, or `target_id`) with one ship flying `"role": "carry"` and the other flying `"role": "ride"`, each naming the other in `partner` (ship name or pilot name). Both ships verify their Displacement Shield is down (waiting up to 15 s if it is already dropping, and refusing fast if it is up so `shield_at_rest` or a preceding `shield` step lowers it), close up within carry range (`gap_m`, default `35` m, max `150` m), and come to rest. The carrier plots with `along: [partner]` so it verifies carry weight appeared in `cast_plot` (retrying if the partner drifted out or its mass is not in the field yet) before committing; once arrived, the carrier checks whether the partner is present and waits up to 90 s if the partner stayed behind. The passenger waits for the carry transit (staying in the ride loop across intermediate midpoint legs); when carried, it logs `duo_cast_done` including `post_carry_cooldown_s` and `post_carry_settle_left_s` from `get_cast_quote` so operators can verify post-carry cast cooldown directly; if the carrier departs without it after carry range was reached (or `wait_s` expires), the passenger casts after to the same destination at once.
- A `laid_cast` lays three Cast Torches from the hold round the ship and casts from them, to another star (`system`) or to a `point`. It takes no fuel and reaches much farther than a fitted cast, but comes down about four times as far off its aim as the game quotes. Without `min_chance` and without spare Torches, the step still casts: it records the quoted hit `chance` and `spare_torches` in the decision log and step result, and emits a `laid_cast_alert` (and operator notice) when no spare set of three Cast Torches is aboard after the lay. A mission that wants a hit-chance floor sets `min_chance` (between 0 exclusive and 1), and only then is the cast refused before laying anything when the chance is below it. The step still refuses when there would be no way back (unless `one_way` is set): no route of Stargates that the game knows, no three more Torches that would hit this system as surely, and the target is not the home system. For a system the pilot has not been to, the mission has to give the size in light seconds (`size_ls`), because until then the star map shows only a guess, which was 2 and 14 times too large for two systems. Once the pilot has been there, the number on the map counts. The Torches take every ship that lies completely inside their ring, and leave one that reaches out of it. A hull within 500 m therefore has to be named in `along`, and when a named one did not come along, the mission ends and says so. From a ship that somebody else flies and that is not named, a `laid_cast` keeps the same 2.5 km as a `cast` when it lays the Torches, and first gets away from it when it is to take nobody along. A hull merged to the ship is part of it and needs no name. When something is in the line of the cast, such as the Stargate the ship has just come through, the ship flies 50 km aside first, twice at most. The step refuses when the line is blocked from there too, and does not fly aside when a hull is named in `along`, because that would stay behind. The capacitor is empty after the lay, so the ship cannot Leap away for a while. When a cast to another star misses it, the step fails at once, and the daemon tries it again from where the ship came down, with three more Torches.
- A `laid_cast` to a `point` may also go into the Caustics, the empty space beyond a system's edge. A system ends 2.5 times as far from its star as its outermost Stargate, and a ship that comes down beyond that is in a place of its own with a number for a name, which no Stargate leads to or from. So the step refuses such a point, and one so near the edge that the ship might come down beyond it, unless three more Torches are aboard for the cast back. From out there, as from any system without Stargates, a `laid_cast` goes to any system (refusing only if `min_chance` is set and the quoted chance is below it). In case the star map has no answers there, give the `system` of that cast as a number, with its `size_ls`.
- A `jump` with `gate_to` casts to a gate more than 500 km away first, as `cast` with `gate_to` does, and comes down about 60 km from it. It loads fuel from the hold as a `cast` with `refuel` does. So a way through several gates takes one `jump` for each. A dry run tells how many `casts` each `cast` and `jump` takes, which is none for a `jump` near its gate or after a cast to it, and marks a step as `unseen` when what it looks for only shows once the ship is there. A `jump` goes to its gate by Leap where that [costs less than the engines](#flights). When `--detour-hook` reports the way clear, the Leap passes 2 km beside the gate's ball, whose size the game tells, and the ship jumps while it still coasts, about 7 s after the Leap. Otherwise the Leap is let go so that the ship comes to rest before the ball, within jump range, and a second short Leap follows when it ends too far out.
- A `scan_around` step sweeps 10 overlapping 45-degree directional scans from the ship's current stop to cover the full 3D sphere (every direction lies within 42.4 degrees of at least one cone). The ship needs a Directional Scanner and a Gravity Sensor, and the mission needs the `observe` and `ship` scopes (after a Stargate jump, the daemon ends the post-jump gate cloak before running `scan_around`, loot, or module steps). Because far ships discovered by a scan may stay listed for only 1 to 10 s, the step watches `object_added` and `scan_finished` and immediately records every player ship it sees (with `ball_id`, `name`, `type_name`, `pilot_name`, `pilot_id`, `owner_name`, `owner_id`, `empty_hull`, `distance_m`, and unit `direction`) in both its step result and a `scan_around` decision log record. A cone that fails with `NOT_ENOUGH_ENERGY` retries after a short recharge wait; other refusals, such as an active Mass Displacement Shield, fail the step with the game's reason.
- A `leap_bursts` step flies short Leaps where the ship is, to measure them, in JSON only: `{"do": "leap_bursts", "bursts_s": [0.25, 0.5, 1], "repeats": 3, "throttles": [1, 0]}`, which are also its defaults. Each burst starts from rest: the ship sets the throttle, holds the yaw key to turn its nose to the side that points back to where the step began (with Assisted Flight off, which the key needs, and on again after it), engages the Leap once the nose has turned 20 degrees (or after 3 s), and lets go as long after the game answered as the burst lasts. The key stays down until 3 s after the release, so the readings show whether the nose turns on during the Leap; a `fly_to` would not show it, since setting the throttle ends a guided flight and so does the Leap. It reads `get_flight_input` some 20 times a second, from the turn until 3 s after the release. Each burst goes to the log as a `leap_burst` decision: the length, the throttle, the nose at the start, the way it turns, the yaw it held (1 or -1, whichever turns the nose that way), each order with the milliseconds at which it was sent and answered and any error, and each reading as `[asked_ms, answered_ms, velocity, forward, throttle]`, all counted from the start of the burst. No burst starts while a ship other than a friend's is within `clear_m`, by default 30 km, and the step ends after three Leaps in a row that the game refuses. The Leaps burn fuel.

## Wreck rounds

A `wreck_round` needs no list of places. `{"do": "wreck_round", "return_to": [0, 0, 0]}` casts to the wreck field of the system that should bring the most wrecks a minute, loots it, chooses the next one from there, and comes home when none is left, when its 63 minutes are over, or when the fuel runs low. It goes by [what the atlas and you know](#how-a-round-chooses-its-fields) of the fields. With `lookouts` it goes through that list in its order instead, and with an empty list, `[]`, it loots only what is in view where the ship is.

At each lookout the round scans toward the `beacons` and loots what it found, nearest first, before it goes on to the next. One scan shows all wrecks within 45 degrees of its aim, so beacons up to 30 degrees apart share a scan. The ship needs a Directional Scanner and a Gravity Sensor for that, and a round without them ends before it sets out. When the way to a lookout is blocked and the cast lands 20 or 50 km beside it, or when the cast breaks that near to it, the ship scans from there. When the game refuses a scan, for example while the ship's own Mass Displacement Shield is up, the step fails with what the game says. A scan may show a wreck for only 3 s, so the round looks the moment something comes into view and goes by the place it saw. A wreck farther than `cast_over_m` waits while a lookout ahead is nearer to it or should bring more wrecks a minute, and until the fuel covers the lookouts ahead as well. Of those, the one from which the ship gets to the most wrecks a minute goes first. Before the round sets out for a wreck that is out of view, it scans toward it again. If that no longer shows it, because the game has replaced it or someone has emptied it, the round leaves it out and goes on with what the scan does show. A wreck farther away than any of its kind has shown cannot be judged like this, so the ship goes there. Some wrecks show only in a scan, even when the ship is beside them. The round then scans there as well, and loots the wreck before it drops out of view. The round also loots dead raiders within 40 km. Any stop (lookout or wreck) where armed non-peaceful ferals are listed within 50 km, or where listed raiders could kill or corrupt the ship, is never entered blindly: without `clear`, the round skips the stop (and if a feral pack appears on `list_ships` after a cast or mid-approach, it stops short and turns away before entering reach). With `clear` (such as `"clear": {}` or `"clear": {"weapon": "Railgun", "min_range_m": 25000, "max_shots": 40}` in JSON, or `wreck_round clear` / `clear="Railgun"` in plain text, requiring the `combat` scope and `fire` right), the round first checks weapon, ammo, `max_shots`, and whether clearing the listed pack over the full clearing duration plus an abort-cast margin stays within the 10% death-chance limit, 40% hull budget, Corruption limit, and 20 HP/s weapon-heat ceiling. Only packs shown to be survivable are cleared from standoff via `kite_drill` and then looted once verified clear; unsurvivable packs are skipped. Missions and `wreck_round` steps can also carry `avoid_zones` (using the same `name`, optional `solar_system_id`, `position`, `radius_m` schema as `overlay.toml`, or `avoid "Name" x y z radius_m [system=ID]` in plain-text mission headers), which travel with the order, merge with `overlay.toml` while it runs, and are honoured when the round picks its own fields. The round visits each wreck once, leaves out one that no cast or flight reaches, and leaves what it threw out to make room where it is. Before setting out from a wreck when others remain in view, it checks line of sight toward the nearest wrecks within Leap reach and prefers a free wreck over one behind an obstacle up to 235 km farther off. When flying aside around obstacles slows an approach so that the remaining distance at the observed pace would take longer than reaching another wreck (or the next field when time is short), it puts that wreck off and turns to the next one, returning only if the way clears from there. At its end it merges the stacks in the hold (`stack_all`), because all loot comes in stacks of its own, and with many hundred of them the game takes up to half a minute for an order on the hold, such as the one to collect a print. Its record names how many `stacks` are left. To a wreck the ship Leaps where that [costs less than the engines](#flights). When `--detour-hook` reports the way clear, that Leap is aimed to come to rest 1 km beside the wreck, and the ship loots as soon as it is in reach, while it still coasts. The goods come aboard some 3 s after the game has answered the loot, and not at all once the ship is out of reach. So the ship turns toward its next goal meanwhile and leaves when the wreck is empty or nothing more of it fits. Without such a report the Leap ends about 4 km out, and the ship flies the rest.

A `loot_nearby` with `at`, `[x, y, z]` in m, loots the wreck or spawn container nearest to that place, or with `type` the nearest thing of that type, within `radius` of it, 1 km by default, and fails when there is none. What the ship destroys it [loots by itself](safety.md); the mission field `loot_kills` turns that off or limits it.

`room` tells how many m3 of the hold have to be free before each loot: 20 in a `wreck_round`, none in a `loot_nearby`. When less is free, the ship throws out whole stacks until at least three times as much is free, so 60 m3 in a round, and of each good all that may go, because each time takes 3 s and the game allows only five in 5 minutes. It also throws stacks out when a loot does not fit. When only part of a container fits even then, the ship takes modules, packed parts and other made things before ore and other bulk goods. It takes what is bulky and easy to get again, in this order: Emergency Containers, Iron sulfide, Silica, Serpentine, Olivine, Pyroxene, Feldspar, Carbon, Organics, Water. Metal goes only when less than one and a half times `room` is free after that, and only as many stacks of it as that takes: Nickel-iron, Copper, and last Debris and Cargo Debris, because ten pieces of Debris refine into a tonne of Nickel-iron and Copper. A ship with several holds throws out nothing while one of them has `room` free, and otherwise goods from the largest. It keeps at least 60,000 kg of Olivine, 10,000 kg each of Pyroxene and Carbon, 1,000 kg each of Silica and Feldspar, 20,000 kg of Organics, 15,000 kg of Water, and 80,000 kg each of Nickel-iron and Copper. It throws out nothing else.

`keep` names goods of this list of which more has to stay, such as what the ship prints next: `wreck_round keep="Feldspar:27000,Nickel-iron:94000"`, or `"keep": {"Feldspar": 27000, "Nickel-iron": 94000}` in JSON. A `[keep]` table in `overlay.toml`, with a line such as `Nickel-iron = 94000` for each good, holds for every mission that the ship flies, also for what a `kite_drill` loots. Where both name a good, the larger amount counts. One that no hold can take, such as 1e9, keeps all of it.

`drop` names bulk goods from the same list to leave behind even when the hold still has room (ignoring the built-in minimums): `wreck_round drop="Feldspar,Carbon,Silica"`, or `"drop": ["Feldspar", "Carbon", "Silica"]` in JSON, or `drop = ["Feldspar", "Carbon", "Silica"]` in `overlay.toml`. Named goods go overboard first when making room, are jettisoned in one batch before heading home (and after background Debris refining finishes), and never override an item explicitly protected in the ship owner's `overlay.toml` `[keep]`. Naming the same good in both `keep` and `drop` on one step or in one `overlay.toml` is refused.

A ship with a processor online, such as an Emergency Processor, refines the Debris aboard while a mission that loots is on the stack: ten pieces a run and up to ten runs a job, and Cargo Debris in runs of five. The orders for that go out only while the ship does nothing but wait, that is while a cast takes it along, while it recharges for a Leap, and at rest, so a round takes no longer. What a mission crafts in that processor goes first, and `gmind run` ends once the last job is aboard. The pairing needs the scope `industry`, but the mission does not declare it. When the game refuses such an order, the next tries come ever later, and the Debris stays aboard until nothing else is left to throw out.

The lookouts can lie in any number of wreck fields of the system. A cast takes about the same fuel at any distance, so the ship goes from field to field and comes back to `return_to` only after the last. The round fills the tank when it sets out and loads fuel with each cast, unless it has `"refuel": false`. In a list of your own, name the field that brings most first, because the fuel decides how many it gets to: before each lookout, the tanks and the fuel in the hold have to cover the cast there and leave `fuel_floor_kg` (350 kg by default) for the way home. The lookouts that they do not cover are left out. An attack that the ship has to leave, or an error that does not go away, costs a round only the lookout it is at and the wrecks nearest to that one, and the ship goes on with the next. The record of the round lists under `left_out` every lookout and wreck that it did not get to, and why. A `name` tells the lookouts apart there:

```json
{"do": "wreck_round", "repeat": true, "return_to": [0, 0, 0], "lookouts": [
  {"name": "North", "point": [1e9, 0, 0], "beacons": [[1.0001e9, 0, 0]]},
  {"name": "South", "point": [0, 3e9, 0], "beacons": [[0, 3.0001e9, 0]]}
]}
```

### How a round chooses its fields

The game puts the wrecks of a system out again and again at the same places. So the daemon notes in the local atlas where the ship has seen wrecks on its rounds, how many there were each time, and when it last emptied a field. `gmind run` goes by these notes and adds none. Places within 2,000 km of each other are one field, because a scan shows them together. For each field the round estimates how many wrecks it can loot a minute, counting the cast, the scans, and the ways from wreck to wreck, and it lands beside the known place from which that takes the least time. Every wreck counts the same: 991 of them held 1.4 Feral Data on average, and neither their kind nor their field made a difference beyond chance. How far away a field is makes little difference either, because the longest casts take only a few seconds more than the shorter ones.

A field that a ship has emptied counts with the chance that the game has put out new wrecks since. The daemon knows that once it has [seen the game do so](#rounds-that-repeat). Before that the chance grows with the time and is 1 after 73 minutes. The round leaves out a field where it is less than one in two, one that it has emptied itself unless new wrecks have come there for certain, one in an avoid zone, and one that should bring less Feral Data than `min_fd_per_min`. Where fewer than 14 places of a field are known, it also scans on all sides, to find the others. In a system without any known field it does so from where the ship is, and so learns the first one. In a simulation with the wrecks of seven real rounds, the round that chose for itself looted 1.20 wrecks a minute, and one with a list of the same fields made by hand 1.06.

To let it know what others have seen, or fields you know from elsewhere, write them into `wreck-fields.json` beside the atlas file:

```json
{"systems": {"30000001": {"solar_system_id": 30000001, "wreck_fields": [
  {"name": "North", "places": [[1e9, 0, 0], [1.0001e9, 0, 0]], "wrecks": 14, "exchanges": 2, "emptied_ms": 0}
]}}}
```

`places` are the points where wrecks have been, `wrecks` says how many have been seen there in all, and `exchanges` after how many times that the game put them out. `emptied_ms`, which you may leave out, is the time (Unix, in milliseconds) when a ship last emptied the field or set out for it. The round reads the file each time it chooses and never writes it. What your own ship has seen counts for more with every round.

### Queueing the next flying mission (`--next`)

By default, `gmind stack add` and `gmind comms fly` replace the currently flying mission. Pass `--next` to queue a flying mission next in line after the one under way:

- `gmind stack add stack.toml --next next-haul.json`
- `gmind comms fly ALIAS next-haul.json --next`

The queued mission is assigned the next priority number (`max + 1`) and starts automatically the moment the current mission finishes. Queued missions are independent stack entries protected by their own `requires` and fuel/safety floors, so if the preceding mission fails, the queued mission still runs unless its own requirements or fuel/safety checks hold it (or it is removed from the stack).

### Can hand-overs (can_put and can_take)

Two steps handle jetcan transfers between ships in one mission without scripts or fixed sleeps:

- `can_put`: merges split stacks of the requested items (`stack_all`, watching stack count until stable), checks that no non-friend ship is in view, and jettisons the requested items in one order, recording the new container's `ball_id` for the rest of the mission. Set `require_friend: false` when handing off to an unpiloted depot ship of your own.
- `can_take`: loots a jettison can and waits for its goods to arrive in cargo. When `ball_id` is omitted, it takes the can put out by the preceding `can_put` in the same mission. If the can does not fit in a single accepting hold, it takes what fits across all accepting holds via `take_from_container` (splitting stacks across holds as needed) without jettisoning cargo or opening the game's quantity dialog.

A complete one-pilot hand-over to an unpiloted depot ship is four steps: `board_ship` (if needed), `can_put`, `board_ship` (depot), `can_take` (no `ball_id`).

### Mission-level repeat

A `format: 1` JSON mission can set a top-level `repeat` object to loop all of its steps (for example a mining haul that flies out, cuts, returns home, hands ore over to a depot ship, and goes again) without needing a new mission between legs:

```json
"repeat": {
  "until_item": "Pyroxenite",
  "until_amount": 1000,
  "max_rounds": 10,
  "min_salves": 2
}
```

All fields are optional:
- `until_item` and `until_amount`: stop cleanly once cumulative stock gained across rounds (sum of `harvest` `gained_stock` or `wreck_round` `feral_data`, persisted across restarts) or the current hold's quantity of `until_item` reaches `until_amount`. Because cumulative gained stock is tracked across rounds, `until_amount` still works when the ship hands its haul over to a depot ship and ends the round with an empty hold.
- `max_rounds`: hard cap on completed rounds.
- `min_salves`: minimum salves aboard required to start another round.

Between rounds, the daemon also checks hull integrity (stops below 90%) and fuel (stops if below the bingo floor). When another round starts, the daemon resets the mission to step 0, persists `rounds_done` and `repeat_gained` in `daemon_state.json` (so restarts resume where the mission left off), and logs a `repeat_round_done` decision. When a stop condition trips, the mission retires cleanly and logs a `repeat_stopped` decision with `goal_id`, `rounds_done`, `repeat_gained`, and `reason`.

### Rounds that repeat

With `"repeat": true` the daemon flies the round again and again until you take the mission off its stack. The game replaces all wrecks of a system at the same moment, every 63 to 71 minutes, and nothing tells of it from afar. A ship beside wrecks sees it, though, and the daemon writes a `wreck_exchange` record to the log with the moment (`at_ms`) and, from the second one on, the time between two (`every_s`), which stays about the same until the server restarts. A round that waits goes at once then, and as soon as that time is known, each round is due at the next replacement that the last one has not met in its first 10 minutes. Until then the daemon goes by what each round finds. After a round with new wrecks, the next one is due 63 minutes after that round was due. A round that met only wrecks it knew came too early, and the next one is due 40 minutes after its start. In a simulation with the times between replacements measured on four days this found all wrecks, and at least 93% of them when every fifth round had to wait 20 minutes for another mission, or again all once the time between two replacements was known. A round leaves out the wrecks that earlier ones have been to. A mission that you take off the stack and put on it again in the same system waits until its next round is due, also under another id. Without `repeat` a round flies at once.

Between two rounds the ship stays where the last one left it, which is `return_to` if you name one, and other missions and programs may have it. A due round starts when no mission with a smaller number on the stack needs the ship any more, and only in the system where the first one was flown, so give it the largest number. After each round the log gets a `round_done` record with what the round found and the seconds until the next (`next_in_s`). When an attack or an error ends a round at its last lookout, the ship comes back to `return_to`, the record also names the reasons (`errors`), and the next round flies when it is due. Only the daemon repeats a round, and `gmind run` and `gmind stack run` refuse such a mission. Nothing can follow the step in its mission, because it never ends.

With each wreck that a round opens, whether it repeats or not, the log gets a `wrecks_opened` record: how many `wrecks` the round has opened so far, and how much `feral_data` was in them.
