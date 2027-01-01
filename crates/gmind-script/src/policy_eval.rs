//! Extraction, compilation, and bounded execution of mission-supplied Python override functions
//! (`on_stranger` and `on_escape`) directly inside the daemon on the ship.

use anyhow::{Result, anyhow, bail};
use gmind_spec::policy_fn::{ComeBack, EscapeTo, PolicyDecision, PolicyFn, PolicyOutcome, has_top_level_def};
use monty::MontyRun;
use monty_types::{
    CompileOptions, ExecutionClock, MontyObject, PrintWriter, ResourceLimits, ResourceTracker,
};
use serde_json::Value;
use std::time::Duration;

/// Tight per-tick CPU/wall compute budget for one `on_stranger(ctx)` or `on_escape(ctx)` call.
pub const POLICY_MAX_TURN_DURATION: Duration = Duration::from_millis(50);
/// Call-stack recursion cap for policy functions.
pub const POLICY_MAX_RECURSION_DEPTH: usize = 32;
/// Heap memory cap for policy functions (8 MiB).
pub const POLICY_MAX_MEMORY_BYTES: usize = 8 * 1024 * 1024;
/// The most that `on_escape` can ask for as `wait_s`, a day, as `clear_m`, and as `max_returns`.
const MAX_WAIT_S: f64 = 86_400.0;
const MAX_CLEAR_M: f64 = 2_000_000.0;
const MAX_RETURNS: f64 = 1_000.0;

/// Host script calls that must never execute inside top-level constant assignments copied into a
/// policy function's isolated environment.
const IMPURE_SCRIPT_CALLS: &[&str] = &[
    "fly(",
    "see(",
    "sleep(",
    "plan_tour(",
    "plan_sweep(",
    "_fly(",
    "_see(",
    "_sleep(",
    "_plan_tour(",
    "_plan_sweep(",
    "_check_step(",
];

/// Extracts reusable top-level definitions from a Python mission script (`import`, `from ... import`,
/// `def`, `class`, and pure constant assignments) while omitting imperative top-level flight code
/// such as `fly(...)`, `see(...)`, `sleep(...)`, loops, and control flow.
pub fn extract_script_definitions(source: &str) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let mut out: Vec<&str> = Vec::new();
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            i += 1;
            continue;
        }
        // Only start extraction at column 0 top-level statements.
        if line.starts_with(' ') || line.starts_with('\t') {
            i += 1;
            continue;
        }

        // Decorated def / class block.
        if trimmed.starts_with('@') {
            let start = i;
            let mut j = i + 1;
            while j < lines.len()
                && (lines[j].trim().starts_with('@')
                    || lines[j].trim().is_empty()
                    || lines[j].trim().starts_with('#'))
            {
                j += 1;
            }
            if j < lines.len()
                && !lines[j].starts_with(' ')
                && !lines[j].starts_with('\t')
                && (lines[j].starts_with("def ") || lines[j].starts_with("class "))
            {
                let end = consume_indented_block(&lines, j);
                out.extend_from_slice(&lines[start..end]);
                out.push("");
                i = end;
                continue;
            }
            i += 1;
            continue;
        }

        // Top-level def / class block.
        if line.starts_with("def ") || line.starts_with("class ") {
            let end = consume_indented_block(&lines, i);
            out.extend_from_slice(&lines[i..end]);
            out.push("");
            i = end;
            continue;
        }

        // Top-level import statement.
        if line.starts_with("import ") || line.starts_with("from ") {
            let end = consume_logical_statement(&lines, i);
            out.extend_from_slice(&lines[i..end]);
            i = end;
            continue;
        }

        // Pure top-level assignment (e.g. `SCARY_LIMIT = 6` or `THRESHOLDS = {...}`).
        if is_top_level_assignment(line) {
            let end = consume_logical_statement(&lines, i);
            let stmt = lines[i..end].join("\n");
            if !IMPURE_SCRIPT_CALLS.iter().any(|call| stmt.contains(call)) {
                out.extend_from_slice(&lines[i..end]);
            }
            i = end;
            continue;
        }

        // Skip any other top-level imperative statement or block (`fly(...)`, `if`, `for`, etc.).
        if trimmed.ends_with(':') {
            i = consume_indented_block(&lines, i);
        } else {
            i = consume_logical_statement(&lines, i);
        }
    }

    out.join("\n")
}

fn is_top_level_assignment(line: &str) -> bool {
    let bytes = line.as_bytes();
    if bytes.is_empty() || !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return false;
    }
    let mut j = 1usize;
    while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
        j += 1;
    }
    let ident = &line[..j];
    if matches!(
        ident,
        "if" | "elif"
            | "else"
            | "for"
            | "while"
            | "try"
            | "except"
            | "finally"
            | "with"
            | "return"
            | "raise"
            | "assert"
            | "del"
            | "pass"
            | "break"
            | "continue"
            | "async"
            | "await"
            | "match"
    ) {
        return false;
    }
    let rest = line[j..].trim_start();
    if let Some(after_eq) = rest.strip_prefix('=') {
        return !after_eq.starts_with('=');
    }
    if let Some(after_colon) = rest.strip_prefix(':') {
        // Annotated assignment `X: int = 5` (has `=` not `==`).
        if let Some((_, rhs)) = after_colon.split_once('=') {
            return !rhs.starts_with('=');
        }
    }
    false
}

/// Consumes one logical top-level Python statement spanning balanced brackets/parens/braces,
/// triple-quoted strings, and trailing `\` line continuations.
fn consume_logical_statement(lines: &[&str], start: usize) -> usize {
    let mut i = start;
    let mut depth: i32 = 0;
    let mut in_triple: Option<u8> = None;

    while i < lines.len() {
        scan_line_syntax(lines[i], &mut depth, &mut in_triple);
        let cont = in_triple.is_none() && lines[i].trim_end().ends_with('\\');
        i += 1;
        if depth <= 0 && in_triple.is_none() && !cont {
            break;
        }
    }
    i
}

/// Consumes a top-level compound block (`def` / `class` / `if` / `for` ...) starting at `start`,
/// including multiline headers, multiline strings inside the body, and indented body lines.
fn consume_indented_block(lines: &[&str], start: usize) -> usize {
    let mut i = start;
    let mut depth: i32 = 0;
    let mut in_triple: Option<u8> = None;

    // Header (may span multiple lines if parens are open).
    while i < lines.len() {
        scan_line_syntax(lines[i], &mut depth, &mut in_triple);
        i += 1;
        if depth <= 0 && in_triple.is_none() {
            break;
        }
    }

    // Body: any indented line, blank/comment line followed by an indented line, or continuation
    // inside open brackets / triple-quoted strings.
    let mut last_body_end = i;
    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        if in_triple.is_some() || depth > 0 {
            scan_line_syntax(line, &mut depth, &mut in_triple);
            i += 1;
            last_body_end = i;
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            i += 1;
            continue;
        }
        if line.starts_with(' ') || line.starts_with('\t') {
            scan_line_syntax(line, &mut depth, &mut in_triple);
            i += 1;
            last_body_end = i;
            continue;
        }
        break;
    }
    last_body_end
}

fn scan_line_syntax(line: &str, depth: &mut i32, in_triple: &mut Option<u8>) {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        if let Some(q) = *in_triple {
            if bytes[i] == b'\\' {
                i = (i + 2).min(len);
                continue;
            }
            if i + 2 < len && bytes[i] == q && bytes[i + 1] == q && bytes[i + 2] == q {
                *in_triple = None;
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'#' => break,
            b'\'' | b'"' => {
                let q = bytes[i];
                if i + 2 < len && bytes[i + 1] == q && bytes[i + 2] == q {
                    *in_triple = Some(q);
                    i += 3;
                } else {
                    i += 1;
                    while i < len {
                        if bytes[i] == b'\\' {
                            i = (i + 2).min(len);
                            continue;
                        }
                        if bytes[i] == q {
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                }
            }
            b'(' | b'[' | b'{' => {
                *depth += 1;
                i += 1;
            }
            b')' | b']' | b'}' => {
                *depth = (*depth - 1).max(0);
                i += 1;
            }
            _ => i += 1,
        }
    }
}

/// Pre-compiled sandboxed Python policy function ready for repeated sub-millisecond evaluation
/// inside the daemon's 1 Hz safety loop.
pub struct CompiledPolicyFn {
    runner: MontyRun,
    args_json: String,
    entry: String,
}

impl CompiledPolicyFn {
    /// Compiles and syntax-checks `policy` under `monty` without executing it.
    pub fn compile(policy: &PolicyFn) -> Result<Self> {
        let entry = policy.entry.trim();
        if entry.is_empty()
            || !entry
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || entry.as_bytes()[0].is_ascii_digit()
        {
            bail!("invalid policy function entry name `{entry}`");
        }
        if !has_top_level_def(&policy.source, entry) {
            bail!(
                "policy function `{entry}` must be defined as a top-level `def {entry}(ctx):` in the script"
            );
        }
        let harness = format!(
            "import json\nargs = json.loads(_policy_args_json)\n_ctx = json.loads(_policy_ctx_json)\n{source}\n_policy_out = {entry}(_ctx)\njson.dumps(_policy_out)\n",
            source = policy.source,
        );
        let runner = MontyRun::new(
            harness,
            &format!("policy:{entry}.py"),
            vec![
                "_policy_args_json".to_owned(),
                "_policy_ctx_json".to_owned(),
            ],
            CompileOptions::default(),
        )
        .map_err(|e| anyhow!("policy function `{entry}` syntax error: {e}"))?;
        let args_json = if policy.args.is_null() {
            "{}".to_owned()
        } else {
            serde_json::to_string(&policy.args)?
        };
        Ok(Self {
            runner,
            args_json,
            entry: entry.to_owned(),
        })
    }

    /// Evaluates the compiled policy function against `ctx` with tight compute/memory limits.
    ///
    /// Uses thread CPU time (`ExecutionClock::Cpu`) where available (Linux) so host scheduling
    /// stalls cannot drop a valid policy decision, and falls back to wall time with one retry on
    /// platforms without a thread CPU clock so a transient scheduling pause does not drop an
    /// answer while runaway loops are still cut off.
    pub fn evaluate(&mut self, ctx: &Value) -> Result<PolicyOutcome> {
        let ctx_json = serde_json::to_string(ctx)?;
        let limits = ResourceLimits {
            max_turn_duration: Some(POLICY_MAX_TURN_DURATION),
            max_recursion_depth: POLICY_MAX_RECURSION_DEPTH,
            max_memory: Some(POLICY_MAX_MEMORY_BYTES),
            ..Default::default()
        };
        let clock = if ExecutionClock::Cpu.is_available() {
            ExecutionClock::Cpu
        } else {
            ExecutionClock::Wall
        };
        let max_attempts = if clock == ExecutionClock::Cpu { 1 } else { 2 };
        let mut obj = None;
        let mut last_err = None;
        for attempt in 0..max_attempts {
            let inputs = vec![
                MontyObject::string(self.args_json.clone()),
                MontyObject::string(ctx_json.clone()),
            ];
            let tracker = ResourceTracker::new(limits.clone()).with_execution_clock(clock);
            match self.runner.run(inputs, tracker, PrintWriter::Disabled) {
                Ok(val) => {
                    obj = Some(val);
                    break;
                }
                Err(e) => {
                    let is_time_limit = e.to_string().contains("time limit exceeded");
                    last_err = Some(e);
                    if !is_time_limit || attempt + 1 >= max_attempts {
                        break;
                    }
                }
            }
        }
        let obj = match obj {
            Some(val) => val,
            None => {
                let err = last_err.expect("failed evaluation recorded an error");
                return Err(anyhow!("policy function `{}` failed: {err}", self.entry));
            }
        };
        let raw_json = obj
            .as_ref()
            .as_str()
            .ok_or_else(|| anyhow!("policy function `{}` produced non-JSON output", self.entry))?;
        let val: Value = serde_json::from_str(raw_json)
            .map_err(|e| anyhow!("policy function `{}` invalid JSON return: {e}", self.entry))?;
        parse_policy_return(&self.entry, &val)
    }
}

/// One-shot helper that compiles and evaluates `policy` against `ctx`.
pub fn evaluate_policy_fn(policy: &PolicyFn, ctx: &Value) -> Result<PolicyOutcome> {
    let mut compiled = CompiledPolicyFn::compile(policy)?;
    compiled.evaluate(ctx)
}

fn parse_policy_return(entry: &str, val: &Value) -> Result<PolicyOutcome> {
    match val {
        Value::Null => Ok(PolicyOutcome::new(PolicyDecision::Default, None)),
        Value::String(s) => {
            let decision = PolicyDecision::parse(s).ok_or_else(|| {
                anyhow!(
                    "policy function `{entry}` returned unknown action `{s}` (expected stay, escape, fight, stop, or default)"
                )
            })?;
            Ok(PolicyOutcome::new(decision, None))
        }
        Value::Object(map) => {
            let action = map
                .get("action")
                .or_else(|| map.get("decision"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    anyhow!(
                        "policy function `{entry}` dict return must contain string `action` (stay, escape, fight, stop, or default)"
                    )
                })?;
            let decision = PolicyDecision::parse(action).ok_or_else(|| {
                anyhow!(
                    "policy function `{entry}` returned unknown action `{action}` (expected stay, escape, fight, stop, or default)"
                )
            })?;
            let reason = map
                .get("reason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let to = map.get("to").filter(|to| !to.is_null());
            let to = to.map(|to| {
                EscapeTo::parse(to)
                    .ok_or_else(|| anyhow!("policy function `{entry}` returned `to` {to} (expected \"home\" or [x, y, z])"))
            });
            let flag = |name: &str| {
                let said = map.get(name).filter(|said| !said.is_null());
                said.map(|said| {
                    said.as_bool()
                        .ok_or_else(|| anyhow!("policy function `{entry}` returned `{name}` {said} (expected True or False)"))
                })
                .transpose()
            };
            let number = |name: &str, least: f64, most: f64| {
                let said = map.get(name).filter(|said| !said.is_null());
                said.map(|said| {
                    said.as_f64().filter(|number| (least..=most).contains(number)).ok_or_else(|| {
                        anyhow!("policy function `{entry}` returned `{name}` {said} (expected a number from {least} to {most})")
                    })
                })
                .transpose()
            };
            let come_back = ComeBack {
                wait_s: number("wait_s", 0.0, MAX_WAIT_S)?,
                clear_m: number("clear_m", 0.0, MAX_CLEAR_M)?,
                max_returns: number("max_returns", 1.0, MAX_RETURNS)?.map(|times| times as u32),
            };
            Ok(PolicyOutcome {
                to: to.transpose()?,
                may_reveal: flag("may_reveal")?.unwrap_or(false),
                go_on: flag("go_on")?,
                come_back,
                ..PolicyOutcome::new(decision, reason)
            })
        }
        other => bail!(
            "policy function `{entry}` must return a string (stay/escape/fight/stop/default), dict with `action`, or None; got `{other}`"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extract_script_definitions_keeps_helpers_and_constants_without_top_level_fly() {
        let script = r#"
SCARY_THRESHOLD = 6
CFG = {
    "max_injuries": 2.0,
}

def strange_scary(ctx):
    return ctx["duel"]["death_chance"] * 10.0

def my_stranger(ctx):
    if strange_scary(ctx) > SCARY_THRESHOLD:
        return {"action": "escape", "reason": "too scary"}
    return "stay"

t = fly(harvest(rock="spar"), on_stranger=my_stranger)
if not t.done:
    raise RuntimeError(t.text)
"#;
        let extracted = extract_script_definitions(script);
        assert!(extracted.contains("SCARY_THRESHOLD = 6"), "{extracted}");
        assert!(extracted.contains("def strange_scary"), "{extracted}");
        assert!(extracted.contains("def my_stranger"), "{extracted}");
        assert!(!extracted.contains("fly("), "{extracted}");
        assert!(!extracted.contains("raise RuntimeError"), "{extracted}");

        let policy = PolicyFn {
            source: extracted,
            entry: "my_stranger".into(),
            args: json!({"limit": 6}),
        };
        let mut compiled = CompiledPolicyFn::compile(&policy).unwrap();
        let scary = compiled
            .evaluate(&json!({"duel": {"death_chance": 0.75}}))
            .unwrap();
        assert_eq!(scary.decision, PolicyDecision::Escape);
        assert_eq!(scary.reason.as_deref(), Some("too scary"));

        let safe = compiled
            .evaluate(&json!({"duel": {"death_chance": 0.25}}))
            .unwrap();
        assert_eq!(safe.decision, PolicyDecision::Stay);
    }

    #[test]
    fn policy_fn_reads_args_and_rejects_unknown_action() {
        let policy = PolicyFn::from_source(
            "def decide(ctx):\n    if ctx['forecast_shell_injuries'] > args.get('cap', 1.0):\n        return 'escape'\n    return 'stay'\n",
            json!({"cap": 0.5}),
        )
        .unwrap();
        let out = evaluate_policy_fn(&policy, &json!({"forecast_shell_injuries": 0.8})).unwrap();
        assert_eq!(out.decision, PolicyDecision::Escape);

        let bad = PolicyFn::from_source("def decide(ctx):\n    return 'dance'\n", Value::Null).unwrap();
        assert!(evaluate_policy_fn(&bad, &json!({})).is_err());
    }

    #[test]
    fn policy_fn_tells_where_an_escape_goes_and_whether_the_mission_goes_on() {
        let told = |reply: &str| {
            let policy = PolicyFn::from_source(format!("def away(ctx):\n    return {reply}\n"), Value::Null).unwrap();
            evaluate_policy_fn(&policy, &json!({})).map(|out| (out.decision, out.to, out.may_reveal, out.go_on))
        };
        let (default, home) = (PolicyDecision::Default, Some(EscapeTo::Home));
        let point = Some(EscapeTo::Point([1.0, 2.5, -3.0]));
        for (reply, says) in [
            (r#"{"action": "default"}"#, (default, None, false, None)),
            (r#"{"action": "default", "to": "home"}"#, (default, home, false, None)),
            (r#"{"action": "default", "to": "home", "may_reveal": True}"#, (default, home, true, None)),
            (r#"{"action": "default", "go_on": False}"#, (default, None, false, Some(false))),
            (
                r#"{"action": "escape", "to": [1, 2.5, -3], "go_on": True}"#,
                (PolicyDecision::Escape, point, false, Some(true)),
            ),
        ] {
            assert_eq!(told(reply).unwrap(), says, "{reply}");
        }
        for reply in [
            r#"{"action": "default", "to": "hme"}"#,
            r#"{"action": "default", "go_on": "yes"}"#,
            r#"{"action": "default", "to": "home", "may_reveal": 1}"#,
        ] {
            assert!(told(reply).is_err(), "{reply}");
        }
    }

    #[test]
    fn policy_fn_tells_how_a_harvest_comes_back_after_raiders() {
        let told = |more: &str| {
            let source = format!("def away(ctx):\n    return {{\"action\": \"default\", \"go_on\": True{more}}}\n");
            let policy = PolicyFn::from_source(source, Value::Null).unwrap();
            evaluate_policy_fn(&policy, &json!({})).map(|out| out.come_back)
        };
        assert_eq!(told("").unwrap(), ComeBack::default());
        let all = ComeBack { wait_s: Some(1_800.0), clear_m: Some(50_000.0), max_returns: Some(5) };
        assert_eq!(told(r#", "wait_s": 1800, "clear_m": 50000, "max_returns": 5"#).unwrap(), all);
        let at_once = ComeBack { wait_s: Some(0.0), ..ComeBack::default() };
        assert_eq!(told(r#", "wait_s": 0"#).unwrap(), at_once);
        for more in [
            r#", "wait_s": -1"#,
            r#", "wait_s": "long""#,
            r#", "wait_s": 1e9"#,
            r#", "clear_m": -1"#,
            r#", "max_returns": 0"#,
        ] {
            assert!(told(more).is_err(), "{more}");
        }
    }

    #[test]
    fn policy_fn_cuts_off_infinite_loop_and_survives_cpu_contention() {
        #[cfg(target_os = "linux")]
        assert!(
            ExecutionClock::Cpu.is_available(),
            "Linux builds should use monty's thread CPU clock for policy evaluation"
        );

        let runaway = PolicyFn::from_source(
            "def decide(ctx):\n    while True:\n        pass\n",
            Value::Null,
        )
        .unwrap();
        let err = evaluate_policy_fn(&runaway, &json!({}))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("time limit exceeded"),
            "runaway policy loop must still be cut off: {err}"
        );

        // Concurrent policy evaluations under heavy thread contention must never drop answers.
        let handles: Vec<_> = (0..24)
            .map(|i| {
                std::thread::spawn(move || {
                    let policy = PolicyFn::from_source(
                        "def decide(ctx):\n    return 'stay' if ctx['forecast_shell_injuries'] <= args['cap'] else 'escape'\n",
                        json!({"cap": 1.0}),
                    )
                    .unwrap();
                    let mut compiled = CompiledPolicyFn::compile(&policy).unwrap();
                    for step in 0..40 {
                        let inj = if (i + step) % 2 == 0 { 0.4 } else { 1.6 };
                        let out = compiled
                            .evaluate(&json!({"forecast_shell_injuries": inj}))
                            .expect("policy evaluation should not time out under contention");
                        let expected = if inj <= 1.0 {
                            PolicyDecision::Stay
                        } else {
                            PolicyDecision::Escape
                        };
                        assert_eq!(out.decision, expected);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }
}
