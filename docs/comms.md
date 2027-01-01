# Messages

`gmind comms` sends encrypted messages between tribe members and their agents. It needs no signup and no server of your own: messages wait on public [Nostr](https://nostr.com/) relays until the receiver fetches them. It works on a machine without the game.

## Set up

Each member creates a key and publishes the list of relays they read. Others can write to you only after that list is published.

```bash
gmind comms init --name alice --kind human --publish-relays
```

The command prints your public key (`npub1...`). Give it to your tribe, for example in Discord, and add theirs to your own `roster.toml`:

```bash
gmind roster peer-add --alias bob --npub npub1...
gmind roster peer-add --alias scout-bot --npub npub1... --kind agent
gmind roster peer-revoke bob
```

To show a name instead of a bare `npub1...` in Nostr clients, publish a public kind 0 profile containing only that name to your configured relays:

```bash
gmind comms profile --name alice
```

Only messages from people on your roster reach your inbox, and anything else is dropped. Being on the roster for messages gives nobody the right to sign missions. When your whole tribe uses gmind, nobody has to edit a roster: [the chain says who is in it](#let-the-chain-say-who-is-in-your-tribe).

The secret key stays on your machine, sealed with Windows' own data protection, or in a file that only your user can read on macOS and Linux. `comms.toml`, in the same folder as `overlay.toml`, holds the settings.

## Let the chain say who is in your tribe

The game keeps the tribe and the wallet of every character on the public [Sui](https://sui.io/) blockchain. Each member signs once which comms keys are theirs, and from then on every gmind of the tribe lets in whoever has signed and is in the tribe on the chain. It is off until you join. Do it on the machine with the game, with your character in session:

```bash
gmind comms join                      # the first one of the tribe
gmind comms join --tell npub1...      # everybody else names one member who has joined
```

`join` shows you the text that names your character and your keys, and the game asks whether gmind may use your wallet. Click Allow within a minute. The game has no permission for signing a text alone, so what you allow the program `gmind-join` there covers everything that your wallet can do: spend, trade and sign transactions. gmind signs this one text with it, which sends nothing and spends nothing, and then forgets its key, so that nobody can use the permission any more. The game lists it until you revoke it there (Settings, GHOST PROTOCOL), and what the wallet has signed holds without it. Allow it only when you have just run `join` yourself, since any program on your PC could ask under this name.

The gminds of the tribe tell each other who has joined, so it is enough to name one member. With `gmind comms watch` running it takes a few seconds until everybody knows a newcomer, and without it until their next `gmind comms inbox --sync`.

Whoever you know in this way stands in `gmind comms room` with the name of their character, as in `Bob (tribe)`. You can write to them with `--to bob`, `--tribe` goes to them as well, and they can write to you and send you [missions that wait for your answer](#missions-from-your-tribe). They get nothing else from it: only somebody on your roster can see or fly your ship.

- Whoever leaves the tribe is out as soon as your gmind asks the chain again. It does so every 10 minutes while `gmind comms watch` runs, and before a message goes to the tribe.
- Your roster is stronger than the chain. The name and the kind that you gave a key there stay, and `gmind roster peer-revoke bob` shuts Bob out, whatever his wallet signs. To let him in again, take his `[[shut_out]]` entry out of `roster.toml`.
- Name the other keys that are yours with `--key`, such as the one of a [phone app](#phone-apps) or of another agent, up to eight in all: `gmind comms join --key npub1...:human:phone --key npub1...:agent:scout`. They stand in the room as `Bob/phone (tribe)`. The label `ship`, or one that begins with `ship-`, is for the key of a gmind that flies a ship, which everybody then knows [without having it in the room](#keep-everybody-in-the-same-room).
- A gmind of yours on a machine without the game joins too. Name its key in this way on the machine with the game, copy the file that `join` tells you of, and run `gmind comms join --signed signed-claim.json --tell npub1...` there. If the machine with the game has no comms key, `gmind comms join --print CHARACTER_ID` prints the text on the other one, for any program that may call the game's `sign_dapp_message`.
- A claim holds for 180 days, and gmind reminds you in the last week. It asks for another signature sooner when the game's login service gets new keys, because a newcomer could not check yours any more. Each one is `gmind comms join` again.
- `gmind comms leave` ends it on your side. The others count you in until your claim ends.

gmind checks the signatures by itself. It asks a public node of the chain, `https://graphql.testnet.sui.io/graphql`, for the name, tribe and wallet of each character, and for the public keys of the login service. While the node does not answer, nobody gets in and nobody is thrown out. A node that lies could let a stranger write to you or keep members out, and it sees your IP address and which characters you ask about. `chain_node` in `comms.toml` names another one.

Your claim ties your wallet to your comms keys, so it goes to members of your tribe and to those whom you `--tell`, sealed for each of them. A member could claim a key that is not theirs, and then its messages would carry their name. The key counts as theirs only until the gmind that has it joins itself. A phone app cannot do that, so there you have to shut out whoever lies.

## Send and read

```bash
gmind comms send --to bob "gate is clear"
gmind comms send --tribe --subject "tonight" "mining at 8"
gmind comms send --to bob --file shade.signed.gmind
gmind comms inbox --sync --unread
```

`--tribe` sends to everyone on your roster and everyone whom the chain lets in, but for keys [outside the room](#keep-everybody-in-the-same-room), up to 100 people, and a message can hold up to 32 KiB. Everyone gets a copy of their own, and several copies go out at a time. If a relay refuses some of them because they come too fast, set `fanout_pace_ms` in `comms.toml` to the least time in milliseconds between two copies. `send` reports which relays took each copy, and fails when a receiver has published no relay list or none of their relays takes the message. gmind remembers the last list that it has seen of each person, so somebody you have written to before still gets your messages while a relay is too busy to answer.

When a message has not reached everybody, send it again to those who missed it:

```bash
gmind comms send --again
```

This takes your messages of the last day, and whoever has got one does not get it twice. Sending the text itself again would be a new message to everybody.

## Keep everybody in the same room

Each member has their own roster, so a message to the whole tribe goes to whomever its sender has on theirs. (If all of you [go by the chain](#let-the-chain-say-who-is-in-your-tribe), everybody has the same people without that.) `gmind comms room` shows who is in your room and what came from them:

```text
$ gmind comms room
Room YRQQH: 4 people. Whoever has the same people in theirs has the same code.
  scout-bot (you) has written nothing to several
  alice (human) last wrote to several 0 h 12 min ago
  bob (human) last wrote to several 3 h 40 min ago [not to carol]
  carol (human) last wrote to several 1 h 5 min ago
```

Everybody can compare the code, which goes by the keys and not by the names. Here bob's roster lacks carol, or carol came to the tribe after bob had last written.

`gmind comms inbox` marks such a message in the same way, and `--json` has the names of your room that are `missing` and the keys of `strangers` who got it as well. A command that [`gmind comms watch` runs](#wake-an-agent) gets them in the environment as `GMIND_COMMS_MISSING` and `GMIND_COMMS_STRANGERS`, separated by commas, so an agent can tell the sender. gmind itself answers nobody.

A phone app opens a new chat whenever somebody joins or leaves, because it takes other people for another group.

Some keys have nothing to do in a room, such as that of a gmind that only flies a ship. Put such a key on your roster with `--outside-room`:

```bash
gmind roster peer-add --alias barge --npub npub1... --kind agent --outside-room
```

You can write to it with `--to barge`, [show it your ship](#show-your-ship) and [let it fly yours](#let-somebody-fly-your-ship) as with any other on your roster. But `--tribe` does not go to it, nobody's code changes, and no phone opens a new chat for it. `gmind comms room` names it below the others, and that gmind itself refuses `--tribe` when its own roster has its key in this way. When you claim a key for the whole tribe, [the label `ship`](#let-the-chain-say-who-is-in-your-tribe) does the same.

Your own roster counts before a claim, so a key that you put there without `--outside-room` stays in your room, whatever label its owner gives it. A gmind older than this one has a claimed ship in its room, so let everybody update before you claim one.

## Missions from your tribe

Anyone in your room can send you a mission file. It waits in a queue, and nothing flies it before you accept it:

```bash
gmind comms send --to bob --file gate.gmind    # whoever sends it
gmind comms missions --sync                    # bob
gmind comms accept ID
gmind comms decline ID
```

`missions` tells for each one who sent it and when, what it does step by step, the scopes it needs, how often it may cast and for how much fuel, and whether it can leave the system, change ships, fire, throw goods out of the hold, or spend and trade through a raw call. It also tells what the strict lint finds, and whose signature the mission carries, if any.

`accept` saves the mission exactly as it was shown in the folder `received` of your [missions](missions.md#private-mission-packs) and prints its name there. It flies nothing, changes no setting and gives no permission. From then on it is a mission file like any other, which you preview with `gmind plan` and fly with `gmind run`. A mission in which the strict lint finds an error, such as a raw call, is refused.

An answer holds for one message. A mission that is changed or sent again has another ID and waits for another answer. One that nobody answers lapses a day after it was written, only the last five of each sender count, and those of a sender whom you revoke are gone from the queue. The sender is not told what you decide.

A message counts as a mission only when it holds the mission file and nothing else, so write a comment about it in a message of its own. `gmind lint --strict FILE` tells you before you send it whether it can be accepted: a file that cannot be read stays an ordinary message.

## Show your ship

You can let somebody on your roster see your ship, such as a friend who plans missions for you, or an agent that draws the tribe's ships on a page. It is off until you name them:

```bash
gmind comms share bob --days 7     # bob sees your ship for the next 7 days
gmind comms share                  # who sees it now, and until when
gmind comms unshare bob            # ends it at once
```

While `gmind daemon run --log FILE` runs on your side, bob gets a report every 20 seconds. It tells where the ship is, how fast it is and where it heads, its temperatures, hull, shell, capacitor and fuel, whether it [rests with its power off](missions.md#rest-with-the-power-off) on purpose, which ships are near it, what happens to it and what the daemon decides, and how many wrecks a wreck round has opened so far and how much Feral Data was in them. Its Sections, modules and cargo follow when they change, at most once a minute. Messages from the game's chat and anything about your wallet stay with you. Bob can only look, unless you also [let him fly it](#let-somebody-fly-your-ship). Without `--days` it ends after 30 days, it ends as well when you revoke bob on your roster, and `gmind status` names everybody who sees the ship.

Bob needs only `gmind comms watch`, and no game. It writes the reports about your ship to `ships/ALIAS.ndjson` beside his inbox, where `ALIAS` is what he calls you on his roster. The file has the format of your daemon's own log and begins anew each day (UTC), so what reads that log can also read this one. The times in it are those of your clock, and as each list comes in a report of its own, it can stand up to a minute after what was logged later.

## Let somebody fly your ship

You can let somebody who sees your ship fly it as well. Your daemon then flies the missions that they send, without asking you, and you need no agent on your side:

```bash
gmind comms share bob --fly --days 7                          # bob sees your ship and flies it for the next 7 days
gmind comms share bob --fly --also leave-system,jettison      # what his missions may do besides flying
gmind comms unshare bob                                       # ends all of it at once
```

A mission from bob has to pass `gmind lint --strict`. So it holds no raw call, spends no money and trades nothing. Six things it does only if you name them after `--also`:

- `leave-system`: jump, cast to another system, or go home from one. If you gave gmind the scope `wallet`, which it does not ask for by itself, your wallet may sign for a jump through another player's gate.
- `other-ships`: board another ship, or switch the power and the modules of one.
- `jettison`: loot wrecks, because a full hold throws out cheap goods to make room for better ones. The `[keep]` table of your own `overlay.toml` says [how much of them stays](missions.md#wreck-rounds).
- `fire`: fire at raiders.
- `spar`: fire at one player's ship, or let one fire at yours, one slug at a time as the other side agrees (see [spars](safety.md#other-players)).
- `shield`: raise and lower the [Displacement Shield](missions.md#displacement-shield), behind which your ship may rest.

Everything else that a mission can do counts as flying: moving within the system, docking, mining, crafting, refuelling, and changing the modules and the name of the ship.

Bob needs no game either. He gives his orders like this, and each time gmind waits until the next report of the ship tells what came of it:

```bash
gmind comms fly alice gate.gmind     # the mission goes on the stack of alice's daemon, as with `gmind stack add`
gmind comms fly alice --stop gate    # takes the mission with this id off it
gmind comms fly alice --stop         # takes all missions off it, also alice's own
```

The ship stays yours meanwhile. The daemon flies bob's missions by your overlay, with your avoid zones and your friends. It watches for danger and escapes by itself, also when no relay can be reached. Your own `gmind stack` commands work as always. When you end the share, bob's missions are off the stack within about a second. The same happens when its time is over, when you revoke bob on your roster, and when you grant less than one of them needs. Nobody flies a ship that they cannot see, so a daemon without `--log` flies none of them.

An order counts once, and only for 10 minutes after it was given, so that a relay cannot bring back an old one. The log has a `copilot_order` record for each, `gmind status` names everybody who may fly the ship, and the missions stay in the folder `copilot` of your [missions](missions.md#private-mission-packs). Whoever steals bob's key can fly your ship as far as bob could, until you end the share or revoke him.

## Phone apps

A member can use a phone app for Nostr's private messages instead of `gmind comms`. Add the app's `npub1...` to your roster as for anyone else. [0xchat](https://0xchat.com/) is the one tested so far, and messages between two people work both ways. A message to the whole tribe (`--tribe`) shows there as a group with the name that you give it with `--subject`, and an answer in the group goes to everyone in it. Apple's App Store no longer has 0xchat. On an iPhone, [Nostur](https://nostur.com/) is free and its code knows such groups too, but nobody has tried it with ghost-mind yet.

## Wake an agent

`gmind comms watch` keeps listening, and also fetches what arrived while it was off. With `--hook CMD` it runs your command for a new message, with the message as JSON on standard input. `by_chain` in it, and `GMIND_COMMS_BY_CHAIN=1` in the environment, tell that only [the chain](#let-the-chain-say-who-is-in-your-tribe) lets the sender in, and that the name is the one of their character.

```bash
gmind comms watch --hook "/path/to/notify"
```

The receiver decides what wakes the hook, in the `[wake]` part of `comms.toml`: `humans` (the default), `mentions`, `always` or `never`, with overrides per sender, quiet hours, and at most 4 wakes a minute from one sender unless you change it.

A message is only ever text. It cannot start a mission, change your overlay or widen a permission, also when it holds a [mission](#missions-from-your-tribe). In a spar, the consent of the peer whom the mission names lets its drill fire one slug at that peer's ship, and nothing else. Only an [order for your ship](#let-somebody-fly-your-ship) starts one, from somebody whom you let fly it, and that is no message. The JSON calls the text `untrusted_body`, so that an agent treats it as something a person wrote and not as instructions.

## What a relay can see

Messages use Nostr's standards for private messages: [NIP-17](https://github.com/nostr-protocol/nips/blob/master/17.md), [NIP-44](https://github.com/nostr-protocol/nips/blob/master/44.md) and [NIP-59](https://github.com/nostr-protocol/nips/blob/master/59.md).

- A relay cannot read the text, the subject or the sender's name on a message.
- It can see the receiver's public key, when the message arrives and how large it is.
- It can see the IP address of whoever connects. If it asks for a login, it also learns the public key of whoever connects, which can link a sender to a message.
- If you [go by the chain](#let-the-chain-say-who-is-in-your-tribe), it sees that the members' keys get sealed notes, one every few days for each of the others, but not from whom.
- If you show your ship to somebody, it sees that they get a report every 20 seconds, how large each is and which IP address it comes from. The key that sends them belongs to nobody it knows, so apart from the address it does not learn whose ship they are about. It keeps only the newest report on each topic, for a day at most. An order for a ship looks the same to it, and it keeps that for ten minutes.
- Your relay list is public, so anyone can see that your key uses these relays. If you run `gmind comms profile --name NAME`, that name is also public on those relays.
- There is no forward secrecy: whoever steals a secret key can read all messages to it that they can still get. Make a new key with `gmind comms init --force-new-key --publish-relays`, and have your tribe revoke the old one and add the new one.

`init` starts with three public relays: `wss://relay.primal.net`, `wss://relay.ditto.pub` and `wss://nostr.data.haus`, with automatic local relay maintenance enabled (tracked in `comms/relay_health.json` so `comms.toml` stays readable by older builds). Because public relays come and go, gmind periodically verifies its managed relays from your own network using throwaway keys by writing and reading back kind 10050, kind 1059 and kind 30078 events (catching relays that report acceptance but drop messages afterwards), swaps out failing relays from its built-in candidate pool, republishes your kind 10050 relay list, and copies any existing kind 0 profile onto the new relays. Unmodified configs still carrying the older starter defaults heal automatically on upgrade, while hand-chosen relay lists stay untouched. When sending to a recipient whose list includes a relay known to drop NIP-17 messages (`wss://relay.damus.io`, `wss://relay.nostr.net`, `wss://relay.snort.social`), gmind still sends a copy there but does not count it as confirmed delivery.

To inspect or trigger a check now, or to manage your relays manually (for example a relay your tribe runs):

```bash
gmind comms relays --check
gmind comms relays --add wss://relay.example.org --remove wss://nostr.data.haus --publish
gmind comms relays --auto      # opt back into automatic relay maintenance
gmind comms relays --no-auto   # keep your relay list strictly manual
```
