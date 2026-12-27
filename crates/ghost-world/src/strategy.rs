//! Strategies as text: rules that a ship checks once a second, of which the first that holds gives the order.
//!
//! ```text
//! when hull < 60%: keep 2 km, circle
//! when distance > 4.5 km: close to 3 km, weave 20 degrees every 3 s
//! otherwise: hold, jump 0.25 s every 1 s
//! ```
//!
//! A rule can ask only what a pilot or the API can tell. When the other ship fires, loads or casts is not among it: a slug
//! shows itself by hitting. A line is `when CONDITION and CONDITION: ORDER` or `otherwise: ORDER`.
//!
//! - Conditions: `ready`, `reloading`, `can cast`, `safe to cast`, `hit within 5 s`, `not ...`, and `distance`, `hull`, `their
//!   hull`, `battery`, `time`, `target speed` or `misses` compared with `<`, `<=`, `>` or `>=`.
//! - Orders: `hold`, `close to X`, `open to X`, `keep X`, `cast to X` and `leave`, where X is a distance such as `10 km`, `my
//!   reach` or `their reach + 3 km`.
//! - After a comma, how to dodge: `weave 30 degrees every 4 s`, `strafe every 4 s`, `jump 0.5 s every 5 s` (a short Leap
//!   sideways), each also `on their beat`, just after the other ship should have fired, going by the last slug that hit; or
//!   `circle`, round the other ship by short Leaps, by [`crate::circle`]. Dodges are blind: nothing tells a ship that the
//!   other one fires.
//! - `fire: within 2 s` fires at irregular times, so that nobody can follow the beat, and `fire: never` fires no shot that
//!   would break a Leap. `aim: marker` aims as the game's marker does, `aim: average` at the average course; without it a
//!   ship aims its best.
//!
//! [`crate::steer`] flies the order of a rule.

use anyhow::{Context, Result, bail};
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub struct Strategy {
    pub name: String,
    pub rules: Vec<Rule>,
    pub aim: Aim,
    /// It fires at a moment of its choice within so many seconds after its guns are ready, so that nobody knows its beat.
    /// `None` if it never fires, as a shot breaks a Leap and costs energy.
    pub fires_within_s: Option<f64>,
}

/// Where a gunner expects the other ship when the slug arrives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Aim {
    /// Where its drive takes it, slowing down and speeding up counted: the best there is unless it changes course.
    #[default]
    Drive,
    /// Where its present speed would take it, as the game's own marker shows.
    Marker,
    /// Where its average course of the last seconds takes it: for a ship that goes to and fro.
    Average,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Rule {
    /// All of them have to hold.
    pub when: Vec<Test>,
    pub order: Order,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Test {
    pub not: bool,
    pub ask: Ask,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ask {
    /// One of our guns could fire now, if in reach.
    Ready,
    /// All of our guns are being loaded or too hot.
    Reloading,
    CanCast,
    /// A cast that takes us out of the fight would be over before they, Leaping at us from now on, have us in reach.
    SafeToCast,
    /// We were hit within so many seconds.
    HitWithin(f64),
    Is(Reading, Than, Length),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reading {
    Distance,
    Hull,
    TheirHull,
    Battery,
    Time,
    TargetSpeed,
    Misses,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Than {
    Less,
    LessOrEqual,
    More,
    MoreOrEqual,
}

/// A number, or a distance from the end of a ship's reach. In m, s or a share of 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Length {
    pub from: Base,
    pub plus: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Base {
    Zero,
    MyReach,
    TheirReach,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Order {
    pub go: Go,
    pub dodge: Option<Dodge>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Go {
    /// Stay and shoot.
    Hold,
    /// Get at least as close as this, or at least as far, or keep the distance.
    Close(Length),
    Open(Length),
    Keep(Length),
    /// Cast to a point this far from where the other ship is.
    Cast(Length),
    /// Cast or Leap away for good.
    Leave,
}

/// Changes of course against slugs. They are blind, as nothing shows that the other ship fires.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dodge {
    pub how: How,
    pub beat: Beat,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Beat {
    /// Every so many seconds on average, never quite regular.
    Every(f64),
    /// Just after the other ship should have fired, going by the last slug that hit and by how fast its gun fires.
    Theirs,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum How {
    /// Turn from so many degrees on one side of the course to as many on the other. A ship that holds goes sideways on its
    /// engines and turns by so many.
    Weave(f64),
    /// Thrust to one side and then the other, without turning.
    Strafe,
    /// Leap sideways for so many seconds.
    Jump(f64),
    /// Go round the other ship at the distance of the order, by short Leaps.
    Circle,
}

/// What a ship knows when it picks its order.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    pub distance_m: f64,
    pub my_reach_m: f64,
    pub their_reach_m: f64,
    pub hull: f64,
    pub their_hull: f64,
    pub battery: f64,
    pub time_s: f64,
    pub since_hit_s: f64,
    /// Target speed (m/s), or `f64::NAN` while not yet observed.
    pub target_speed_mps: f64,
    /// Consecutive resolved slugs fired at the current target without a hit.
    pub misses: u32,
    pub ready: bool,
    pub reloading: bool,
    pub can_cast: bool,
    pub safe_to_cast: bool,
}

impl Order {
    /// The order with every distance in metres, by the reach of both ships that `look` tells, and none below zero.
    pub fn in_metres(self, look: &Look) -> Self {
        let metres = |length: Length| Length::metres(length.of(look).max(0.0));
        let go = match self.go {
            Go::Close(to) => Go::Close(metres(to)),
            Go::Open(to) => Go::Open(metres(to)),
            Go::Keep(to) => Go::Keep(metres(to)),
            Go::Cast(to) => Go::Cast(metres(to)),
            go @ (Go::Hold | Go::Leave) => go,
        };
        Self { go, ..self }
    }
}

impl Length {
    pub const fn metres(plus: f64) -> Self {
        Self { from: Base::Zero, plus }
    }

    pub fn of(self, s: &Look) -> f64 {
        self.plus
            + match self.from {
                Base::Zero => 0.0,
                Base::MyReach => s.my_reach_m,
                Base::TheirReach => s.their_reach_m,
            }
    }
}

impl Test {
    fn holds(self, s: &Look) -> bool {
        let yes = match self.ask {
            Ask::Ready => s.ready,
            Ask::Reloading => s.reloading,
            Ask::CanCast => s.can_cast,
            Ask::SafeToCast => s.safe_to_cast,
            Ask::HitWithin(seconds) => s.since_hit_s <= seconds,
            Ask::Is(reading, than, limit) => {
                let value = match reading {
                    Reading::Distance => s.distance_m,
                    Reading::Hull => s.hull,
                    Reading::TheirHull => s.their_hull,
                    Reading::Battery => s.battery,
                    Reading::Time => s.time_s,
                    Reading::TargetSpeed => s.target_speed_mps,
                    Reading::Misses => f64::from(s.misses),
                };
                let bound = limit.of(s);
                if !value.is_finite() || !bound.is_finite() {
                    return false;
                }
                match than {
                    Than::Less => value < bound,
                    Than::LessOrEqual => value <= bound,
                    Than::More => value > bound,
                    Than::MoreOrEqual => value >= bound,
                }
            }
        };
        yes != self.not
    }
}

impl Strategy {
    /// Whether it ever leaves the fight.
    pub fn leaves(&self) -> bool {
        self.rules.iter().any(|r| r.order.go == Go::Leave)
    }

    /// Whether it ever circles.
    pub fn circles(&self) -> bool {
        self.rules.iter().any(|r| r.order.dodge.is_some_and(|d| d.how == How::Circle))
    }

    /// The first rule that holds, by its place.
    pub fn rule(&self, s: &Look) -> Option<usize> {
        self.rules.iter().position(|r| r.when.iter().all(|t| t.holds(s)))
    }

    /// The rules of one strategy, one a line.
    pub fn parse(name: &str, text: &str) -> Result<Self> {
        let mut out = Self { name: name.to_owned(), rules: Vec::new(), aim: Aim::default(), fires_within_s: Some(0.0) };
        for (i, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if !line.is_empty() {
                out.read(line).with_context(|| format!("line {} of {name:?}: {line:?}", i + 1))?;
            }
        }
        if out.rules.is_empty() {
            bail!("the strategy {name:?} has no rules");
        }
        Ok(out)
    }

    /// The strategy `text` as our ship flies it, by rules that [`Rule::check_ours`] takes. The guns aim and fire by their
    /// own rules, so it takes no `aim:` or `fire:` line.
    pub fn parse_ours(name: &str, text: &str) -> Result<Self> {
        Self::parse_ours_by(name, text, Rule::check_ours)
    }

    /// As [`Self::parse_ours`], for the moves of a drill, whose rules may also leave by [`Rule::check_ours_leaving`].
    pub fn parse_ours_leaving(name: &str, text: &str) -> Result<Self> {
        Self::parse_ours_by(name, text, Rule::check_ours_leaving)
    }

    fn parse_ours_by(name: &str, text: &str, check: fn(&Rule) -> Result<()>) -> Result<Self> {
        let strategy = Self::parse(name, text)?;
        for rule in &strategy.rules {
            check(rule)?;
        }
        if strategy.aim != Aim::Drive || strategy.fires_within_s != Some(0.0) {
            bail!("the guns aim and fire by their own rules, so the moves take no aim: or fire: line");
        }
        Ok(strategy)
    }

    /// All strategies of a file, in which `[name]` begins each.
    pub fn parse_all(text: &str) -> Result<Vec<Self>> {
        let mut parts: Vec<(String, String)> = Vec::new();
        for line in text.lines() {
            let bare = line.split('#').next().unwrap_or("").trim();
            if let Some(name) = bare.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                parts.push((name.trim().to_owned(), String::new()));
            } else if let Some((_, rules)) = parts.last_mut() {
                rules.push_str(line);
                rules.push('\n');
            } else if !bare.is_empty() {
                bail!("a file of strategies begins with a [name], not with {bare:?}");
            }
        }
        parts.iter().map(|(name, rules)| Self::parse(name, rules)).collect()
    }

    fn read(&mut self, line: &str) -> Result<()> {
        let (head, order) = line.split_once(':').context("a line is `when CONDITION: ORDER`, `otherwise: ORDER` or `aim: average`")?;
        let (head, order) = (head.trim().to_lowercase(), order.trim().to_lowercase());
        if head == "aim" {
            self.aim = match order.as_str() {
                "drive" => Aim::Drive,
                "marker" => Aim::Marker,
                "average" => Aim::Average,
                _ => bail!("a ship aims by `drive`, `marker` or `average`"),
            };
            return Ok(());
        }
        if head == "fire" {
            self.fires_within_s = match order.strip_prefix("within") {
                Some(seconds) => Some(parse_number(seconds)?),
                None if order == "never" => None,
                None => bail!("a ship fires `within 2 s` of being ready, or `never`"),
            };
            return Ok(());
        }
        let when = match head.strip_prefix("when ") {
            Some(tests) => tests.split(" and ").map(|t| parse_test(t.trim())).collect::<Result<_>>()?,
            None if head == "otherwise" || head == "always" => Vec::new(),
            None => bail!("a rule begins with `when CONDITION:` or `otherwise:`"),
        };
        self.rules.push(Rule { when, order: parse_order(&order)? });
        Ok(())
    }
}

fn parse_test(text: &str) -> Result<Test> {
    if let Some(rest) = text.strip_prefix("not ") {
        return Ok(Test { not: true, ask: parse_test(rest.trim())?.ask });
    }
    let ask = match text {
        "ready" => Ask::Ready,
        "reloading" => Ask::Reloading,
        "can cast" => Ask::CanCast,
        "safe to cast" => Ask::SafeToCast,
        _ if text.starts_with("hit within ") => Ask::HitWithin(parse_length(&text[11..])?.plus),
        _ => {
            let at = text.find(['<', '>']).with_context(|| {
                format!("unknown condition {text:?}: use ready, reloading, can cast, safe to cast, hit within 5 s, or compare distance, hull, their hull, battery, time, target speed or misses with <, <=, > or >=")
            })?;
            let reading = match text[..at].trim() {
                "distance" => Reading::Distance,
                "hull" | "my hull" => Reading::Hull,
                "their hull" => Reading::TheirHull,
                "battery" => Reading::Battery,
                "time" => Reading::Time,
                "target speed" | "their speed" => Reading::TargetSpeed,
                "misses" | "consecutive misses" => Reading::Misses,
                other => bail!("cannot compare {other:?}: use distance, hull, their hull, battery, time, target speed or misses"),
            };
            let (than, rhs) = if let Some(rest) = text[at..].strip_prefix("<=") {
                (Than::LessOrEqual, rest)
            } else if let Some(rest) = text[at..].strip_prefix(">=") {
                (Than::MoreOrEqual, rest)
            } else if let Some(rest) = text[at..].strip_prefix('<') {
                (Than::Less, rest)
            } else {
                (Than::More, &text[at + 1..])
            };
            let limit = parse_length(rhs)?;
            if reading != Reading::Distance && limit.from != Base::Zero {
                bail!("only distance can be compared to reach: {text:?}");
            }
            Ask::Is(reading, than, limit)
        }
    };
    Ok(Test { not: false, ask })
}

/// `45 km`, `40%`, `5 s`, `my reach`, `their reach + 3 km`.
fn parse_length(text: &str) -> Result<Length> {
    let text = text.trim();
    for (word, from) in [("my reach", Base::MyReach), ("their reach", Base::TheirReach)] {
        if let Some(rest) = text.strip_prefix(word) {
            let rest = rest.trim();
            let sign = if rest.starts_with('-') { -1.0 } else { 1.0 };
            let plus = if rest.is_empty() { 0.0 } else { sign * parse_number(rest.trim_start_matches(['+', '-']))? };
            return Ok(Length { from, plus });
        }
    }
    Ok(Length::metres(parse_number(text)?))
}

fn parse_number(text: &str) -> Result<f64> {
    let text = text.trim();
    let digits = text.find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(text.len());
    let number: f64 = text[..digits].parse().with_context(|| format!("{text:?} is not a number"))?;
    Ok(match text[digits..].trim() {
        "km" | "km/s" | "kps" => number * 1_000.0,
        "%" | "percent" => number / 100.0,
        "" | "m" | "m/s" | "mps" | "s" | "seconds" | "degrees" => number,
        unit => bail!("unknown unit {unit:?}: use km, m, s, m/s, km/s, degrees or %"),
    })
}

fn parse_order(text: &str) -> Result<Order> {
    let (go, dodge) = text.split_once(',').map_or((text, None), |(go, dodge)| (go, Some(dodge)));
    let go = match go.trim() {
        "hold" => Go::Hold,
        "leave" => Go::Leave,
        other => {
            let (verb, length) = other.split_once(' ').with_context(|| unknown_order(other))?;
            let length = parse_length(length.trim().trim_start_matches("in ").trim_start_matches("out ").trim_start_matches("to "))?;
            match verb {
                "close" => Go::Close(length),
                "open" => Go::Open(length),
                "keep" => Go::Keep(length),
                "cast" => Go::Cast(length),
                _ => bail!(unknown_order(other)),
            }
        }
    };
    Ok(Order { go, dodge: dodge.map(|d| parse_dodge(d.trim())).transpose()? })
}

fn unknown_order(text: &str) -> String {
    format!("unknown order {text:?}: use hold, close to 10 km, open to 60 km, keep 40 km, cast to 8 km or leave")
}

fn parse_dodge(text: &str) -> Result<Dodge> {
    if text == "circle" {
        return Ok(Dodge { how: How::Circle, beat: Beat::Every(f64::INFINITY) });
    }
    let unknown = || format!("unknown dodge {text:?}: use `weave 30 degrees`, `strafe` or `jump 0.5 s`, and `every 4 s` or `on their beat`, or `circle`");
    let (how, beat) = match text.strip_suffix("on their beat") {
        Some(how) => (how, Beat::Theirs),
        None => {
            let (how, every) = text.split_once("every").with_context(unknown)?;
            (how, Beat::Every(parse_number(every)?))
        }
    };
    let how = match how.trim() {
        "strafe" => How::Strafe,
        other => match other.split_once(' ').with_context(unknown)? {
            ("weave", degrees) => How::Weave(parse_number(degrees)?),
            ("jump", seconds) => How::Jump(parse_number(seconds)?),
            _ => bail!(unknown()),
        },
    };
    if matches!(beat, Beat::Every(seconds) if seconds < 0.5) {
        bail!("a ship cannot dodge more often than every 0.5 s");
    }
    Ok(Dodge { how, beat })
}

impl fmt::Display for Length {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let km = self.plus.abs() / 1_000.0;
        let reach = match self.from {
            Base::Zero => return write!(f, "{km} km"),
            Base::MyReach => "my reach",
            Base::TheirReach => "their reach",
        };
        match self.plus {
            0.0 => f.write_str(reach),
            plus => write!(f, "{reach} {} {km} km", if plus < 0.0 { '-' } else { '+' }),
        }
    }
}

impl fmt::Display for Test {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.not {
            f.write_str("not ")?;
        }
        match self.ask {
            Ask::Ready => f.write_str("ready"),
            Ask::Reloading => f.write_str("reloading"),
            Ask::CanCast => f.write_str("can cast"),
            Ask::SafeToCast => f.write_str("safe to cast"),
            Ask::HitWithin(seconds) => write!(f, "hit within {seconds} s"),
            Ask::Is(reading, than, limit) => {
                let than = match than {
                    Than::Less => "<",
                    Than::LessOrEqual => "<=",
                    Than::More => ">",
                    Than::MoreOrEqual => ">=",
                };
                let percent = (limit.plus * 100.0).round();
                match reading {
                    Reading::Distance => write!(f, "distance {than} {limit}"),
                    Reading::Hull => write!(f, "hull {than} {percent}%"),
                    Reading::TheirHull => write!(f, "their hull {than} {percent}%"),
                    Reading::Battery => write!(f, "battery {than} {percent}%"),
                    Reading::Time => write!(f, "time {than} {} s", limit.plus),
                    Reading::TargetSpeed => write!(f, "target speed {than} {} m/s", limit.plus),
                    Reading::Misses => write!(f, "misses {than} {}", limit.plus),
                }
            }
        }
    }
}

impl fmt::Display for Order {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self.go {
            Go::Hold => f.write_str("hold")?,
            Go::Leave => f.write_str("leave")?,
            Go::Close(to) => write!(f, "close to {to}")?,
            Go::Open(to) => write!(f, "open to {to}")?,
            Go::Keep(to) => write!(f, "keep {to}")?,
            Go::Cast(to) => write!(f, "cast to {to}")?,
        }
        let Some(dodge) = self.dodge else { return Ok(()) };
        match dodge.how {
            How::Weave(degrees) => write!(f, ", weave {degrees} degrees")?,
            How::Strafe => f.write_str(", strafe")?,
            How::Jump(seconds) => write!(f, ", jump {seconds} s")?,
            How::Circle => return f.write_str(", circle"),
        }
        match dodge.beat {
            Beat::Every(seconds) => write!(f, " every {seconds} s"),
            Beat::Theirs => f.write_str(" on their beat"),
        }
    }
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if self.when.is_empty() {
            return write!(f, "otherwise: {}", self.order);
        }
        let tests: Vec<String> = self.when.iter().map(Test::to_string).collect();
        write!(f, "when {}: {}", tests.join(" and "), self.order)
    }
}

/// As `parse` takes it.
impl fmt::Display for Strategy {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for rule in &self.rules {
            writeln!(f, "{rule}")?;
        }
        match self.aim {
            Aim::Drive => {}
            Aim::Marker => writeln!(f, "aim: marker")?,
            Aim::Average => writeln!(f, "aim: average")?,
        }
        match self.fires_within_s {
            Some(0.0) => Ok(()),
            Some(seconds) => writeln!(f, "fire: within {seconds} s"),
            None => writeln!(f, "fire: never"),
        }
    }
}

impl Rule {
    /// Whether our ship can fly the rule: it asks only what the ship can tell, the distance, its hull, its battery and the
    /// time, and orders only what its helm flies, while it fires at its own beat and the escape casts and leaves. The reach
    /// of the other ship and the beat of its shots are not known, and the helm does not strafe.
    pub fn check_ours(&self) -> Result<()> {
        self.check_ours_by(false)
    }

    /// As [`Self::check_ours`], where the rule may also leave, as in a drill: the drill then ends, and the escape gets the
    /// ship away.
    pub fn check_ours_leaving(&self) -> Result<()> {
        self.check_ours_by(true)
    }

    fn check_ours_by(&self, may_leave: bool) -> Result<()> {
        let theirs = |length: Length| length.from == Base::TheirReach;
        for test in &self.when {
            match test.ask {
                Ask::Is(_, _, limit) if theirs(limit) => bail!("their reach is not known: {self}"),
                Ask::Is(
                    Reading::Distance | Reading::Hull | Reading::Battery | Reading::Time | Reading::TargetSpeed,
                    ..,
                ) => {}
                Ask::Is(Reading::Misses, ..) if may_leave => {}
                _ => bail!("the ship cannot tell whether {test}: {self}"),
            }
        }
        match self.order.go {
            Go::Leave if may_leave => {}
            Go::Cast(_) => bail!("casts are the escape's, not the moves': {self}"),
            Go::Leave => bail!("leaving a fight is the escape's, not the moves': {self}"),
            Go::Close(to) | Go::Open(to) | Go::Keep(to) if theirs(to) => bail!("their reach is not known: {self}"),
            _ => {}
        }
        match self.order.dodge.map(|dodge| (dodge.how, dodge.beat)) {
            Some((How::Strafe, _)) => bail!("the helm does not strafe: {self}"),
            Some((_, Beat::Theirs)) => bail!("their beat is not known: {self}"),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn our_ship_takes_only_rules_that_it_can_tell_and_its_helm_flies() {
        let flown = "when hull < 60%: keep 2 km, circle\nwhen distance > 4.5 km: close to 3 km, weave 20 degrees every 3 s\n\
            when battery < 20% and time > 60 s: open to 30 km\nwhen distance > my reach - 2 km: close to my reach - 5 km\n\
            otherwise: hold, jump 0.25 s every 1 s";
        assert_eq!(Strategy::parse_ours("moves", flown).unwrap().rules.len(), 5);
        for (line, why) in [
            ("when their hull < 50%: hold", "cannot tell whether their hull < 50%"),
            ("when ready: hold", "cannot tell whether ready"),
            ("when hit within 5 s: open to 60 km", "cannot tell whether hit within 5 s"),
            ("when distance < their reach: open to 30 km", "their reach is not known"),
            ("otherwise: keep their reach + 3 km", "their reach is not known"),
            ("otherwise: leave", "the escape's"),
            ("when distance > 25 km: cast to 6 km", "the escape's"),
            ("otherwise: hold, strafe every 4 s", "does not strafe"),
            ("otherwise: hold, jump 0.25 s on their beat", "their beat is not known"),
            ("otherwise: hold\nfire: never", "no aim: or fire: line"),
            ("otherwise: hold\naim: marker", "no aim: or fire: line"),
        ] {
            let error = format!("{:#}", Strategy::parse_ours("moves", line).unwrap_err());
            assert!(error.contains(why), "{line}: {error}");
            let rule = &Strategy::parse("moves", line).unwrap().rules[0];
            assert_eq!(rule.check_ours().is_ok(), why.contains("aim:"), "{line}");
            // A drill's moves may leave, and nothing else more.
            let leaves = line.ends_with(": leave");
            assert_eq!(Strategy::parse_ours_leaving("moves", line).is_ok(), leaves, "{line}");
        }
        let drill = "when target speed > 500 m/s: leave\nwhen misses >= 2: leave\nwhen distance < 13 km: leave\nwhen distance > 16 km: close to 16 km\notherwise: hold";
        let parsed = Strategy::parse_ours_leaving("moves", drill).unwrap();
        assert_eq!(parsed.rules[0].order.go, Go::Leave);
        assert_eq!(parsed.rules[1].order.go, Go::Leave);
        assert_eq!(Strategy::parse_ours_leaving("moves", &parsed.to_string()).unwrap(), parsed);
        assert!(Strategy::parse_ours("moves", "when target speed > 0.5 km/s: open to 30 km\notherwise: hold").is_ok());
        assert!(Strategy::parse_ours("moves", "when misses >= 2: open to 30 km\notherwise: hold").is_err());
    }

    #[test]
    fn strategies_read_and_print_back_the_same() {
        let file = "[hurt, then round]\nwhen hull < 60%: keep 2 km, circle\nwhen distance > 4.5 km: close to 3 km, weave 20 degrees every 3 s\n\
            otherwise: hold, jump 0.25 s every 1 s\n\n# Comment.\n[out while reloading]\nwhen reloading: open to their reach + 8 km\n\
            when distance > my reach - 2 km: close to my reach - 5 km\notherwise: hold, strafe every 4 s\n[safe]\n\
            when safe to cast: leave\nwhen can cast and distance > 25 km: cast to 6 km\nwhen not ready and hit within 5 s: open to 60 km\n\
            when their hull < 30% and battery > 50% and time < 120 s: close to 4 km\notherwise: open to 1000 km\nfire: never";
        let strategies = Strategy::parse_all(file).unwrap();
        assert_eq!(strategies.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["hurt, then round", "out while reloading", "safe"]);
        let more = "otherwise: keep my reach - 3 km, jump 0.25 s on their beat\naim: average\nfire: within 1.5 s";
        let more = [more, "otherwise: leave\nfire: never"].map(|rules| Strategy::parse("more", rules).unwrap());
        for s in strategies.iter().chain(&more) {
            assert_eq!(&Strategy::parse(&s.name, &s.to_string()).unwrap(), s);
        }
        let first = &strategies[0].rules;
        assert_eq!(first[0].order, Order { go: Go::Keep(Length::metres(2_000.0)), dodge: Some(Dodge { how: How::Circle, beat: Beat::Every(f64::INFINITY) }) });
        assert_eq!(first[1].when, [Test { not: false, ask: Ask::Is(Reading::Distance, Than::More, Length::metres(4_500.0)) }]);
        assert_eq!(first[2].order.dodge, Some(Dodge { how: How::Jump(0.25), beat: Beat::Every(1.0) }));
    }

    #[test]
    fn the_first_rule_that_holds_gives_the_order() {
        let s = Strategy::parse("t", "when reloading and distance < their reach + 3 km: open to 60 km\nwhen target speed > 500 m/s: leave\nwhen misses >= 2: leave\nwhen hull < 40%: leave\notherwise: hold").unwrap();
        let mut look = Look {
            distance_m: 37_000.0, my_reach_m: 45_000.0, their_reach_m: 35_000.0, hull: 1.0, their_hull: 1.0, battery: 1.0, time_s: 0.0,
            since_hit_s: 99.0, target_speed_mps: f64::NAN, misses: 0, ready: false, reloading: true, can_cast: false, safe_to_cast: false,
        };
        assert_eq!(s.rules[s.rule(&look).unwrap()].order.go, Go::Open(Length::metres(60_000.0)));
        look.distance_m = 38_500.0;
        // Unknown target speed (NaN) never triggers target speed > 500 m/s.
        assert_eq!(s.rules[s.rule(&look).unwrap()].order.go, Go::Hold);
        look.target_speed_mps = 600.0;
        assert_eq!(s.rules[s.rule(&look).unwrap()].order.go, Go::Leave);
        look.target_speed_mps = 100.0;
        look.misses = 1;
        assert_eq!(s.rules[s.rule(&look).unwrap()].order.go, Go::Hold);
        look.misses = 2;
        assert_eq!(s.rules[s.rule(&look).unwrap()].order.go, Go::Leave);
        look.misses = 0;
        look.hull = 0.3;
        assert_eq!(s.rules[s.rule(&look).unwrap()].order.go, Go::Leave);
        // Unknown target speed also does not trigger under `not`.
        let negated = Strategy::parse("neg", "when not target speed < 100 m/s: leave\notherwise: hold").unwrap();
        look.target_speed_mps = f64::NAN;
        assert_eq!(negated.rules[negated.rule(&look).unwrap()].order.go, Go::Hold);
        look.target_speed_mps = 200.0;
        assert_eq!(negated.rules[negated.rule(&look).unwrap()].order.go, Go::Leave);
    }

    #[test]
    fn mistakes_are_named() {
        let error = |text: &str| format!("{:#}", Strategy::parse("t", text).unwrap_err());
        assert!(error("when loaded: hold").contains("unknown condition"));
        assert!(error("otherwise: flee").contains("unknown order"));
        assert!(error("otherwise: hold, wiggle every 4 s").contains("unknown dodge"));
        assert!(error("when distance < 10 miles: hold").contains("unknown unit"));
        assert!(error("hold").contains("line 1"));
        assert!(error("# nothing").contains("no rules"));
    }
}
