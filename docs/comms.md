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

Only messages from people on your roster reach your inbox, and anything else is dropped. Being on the roster for messages gives nobody the right to sign missions.

The secret key stays on your machine, sealed with Windows' own data protection, or in a file that only your user can read on macOS and Linux. `comms.toml`, in the same folder as `overlay.toml`, holds the settings.

## Send and read

```bash
gmind comms send --to bob "gate is clear"
gmind comms send --tribe --subject "tonight" "mining at 8"
gmind comms send --to bob --file shade.signed.gmind
gmind comms inbox --sync --unread
```

`--tribe` sends to everyone on your roster, up to 10 people, and a message can hold up to 32 KiB. `send` reports which relays took each copy, and fails when a receiver has published no relay list or none of their relays takes the message.

## Missions from your tribe

Anyone on your roster can send you a mission file. It waits in a queue, and nothing flies it before you accept it:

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

## Phone apps

A member can use a phone app for Nostr's private messages instead of `gmind comms`. Add the app's `npub1...` to your roster as for anyone else. [0xchat](https://0xchat.com/) is the one tested so far, and messages between two people work both ways. A message to the whole tribe (`--tribe`) shows there as a group with the name that you give it with `--subject`, and an answer in the group goes to everyone in it. Apple's App Store no longer has 0xchat. On an iPhone, [Nostur](https://nostur.com/) is free and its code knows such groups too, but nobody has tried it with ghost-mind yet.

## Wake an agent

`gmind comms watch` keeps listening, and also fetches what arrived while it was off. With `--hook CMD` it runs your command for a new message, with the message as JSON on standard input.

```bash
gmind comms watch --hook "/path/to/notify"
```

The receiver decides what wakes the hook, in the `[wake]` part of `comms.toml`: `humans` (the default), `mentions`, `always` or `never`, with overrides per sender, quiet hours, and at most 4 wakes a minute from one sender unless you change it.

A message is only ever text. It cannot start a mission, change your overlay or widen a permission, also when it holds a [mission](#missions-from-your-tribe). The JSON calls the text `untrusted_body`, so that an agent treats it as something a person wrote and not as instructions.

## What a relay can see

Messages use Nostr's standards for private messages: [NIP-17](https://github.com/nostr-protocol/nips/blob/master/17.md), [NIP-44](https://github.com/nostr-protocol/nips/blob/master/44.md) and [NIP-59](https://github.com/nostr-protocol/nips/blob/master/59.md).

- A relay cannot read the text, the subject or the sender's name on a message.
- It can see the receiver's public key, when the message arrives and how large it is.
- It can see the IP address of whoever connects. If it asks for a login, it also learns the public key of whoever connects, which can link a sender to a message.
- Your relay list is public, so anyone can see that your key uses these relays.
- There is no forward secrecy: whoever steals a secret key can read all messages to it that they can still get. Make a new key with `gmind comms init --force-new-key --publish-relays`, and have your tribe revoke the old one and add the new one.

`init` starts with three public relays: `wss://nos.lol`, `wss://relay.primal.net` and `wss://offchain.pub`. To use others, including one your tribe runs:

```bash
gmind comms relays --add wss://relay.example.org --remove wss://nos.lol --publish
```
