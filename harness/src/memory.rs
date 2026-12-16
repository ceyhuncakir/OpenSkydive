//! Bounded working memory and periodic reflection checkpoints for long-horizon tasks.

use std::collections::VecDeque;

const MAX_NOTE_CHARS: usize = 1200;
const MAX_ITEM_CHARS: usize = 180;
const MAX_FACTS: usize = 6;
const MAX_LEDGER: usize = 16;

pub struct WorkingMemory {
    note: String,
    facts: VecDeque<String>,
    ledger: VecDeque<String>,
    last_reflection_step: u32,
    reflect_every: u32,
}

impl WorkingMemory {
    pub fn new(reflect_every: u32) -> Self {
        Self {
            note: String::new(),
            facts: VecDeque::new(),
            ledger: VecDeque::new(),
            last_reflection_step: 1,
            reflect_every,
        }
    }

    pub fn update_note(&mut self, note: &str) {
        let trimmed = note.trim();
        if trimmed.is_empty() {
            return;
        }
        self.note = clamp_chars(trimmed, MAX_NOTE_CHARS);
    }

    pub fn record_step(&mut self, step: u32, summary: &str) {
        let item = clamp_chars(&format!("step {step}: {}", one_line(summary)), MAX_ITEM_CHARS);
        if self.ledger.len() >= MAX_LEDGER {
            self.ledger.pop_front();
        }
        self.ledger.push_back(item);
    }

    pub fn record_fact(&mut self, fact: &str) {
        let line = one_line(fact);
        if line.is_empty() {
            return;
        }
        let item = clamp_chars(&line, MAX_ITEM_CHARS);
        if self.facts.back().is_some_and(|prev| prev == &item) {
            return;
        }
        if self.facts.len() >= MAX_FACTS {
            self.facts.pop_front();
        }
        self.facts.push_back(item);
    }

    pub fn should_reflect(&self, step: u32, stuck: bool) -> bool {
        step > 1
            && (stuck
                || (self.reflect_every > 0
                    && step.saturating_sub(self.last_reflection_step) >= self.reflect_every))
    }

    pub fn mark_reflected(&mut self, step: u32) {
        self.last_reflection_step = step;
    }

    /// Rendered right before `<observation>` on step >= 2 so `messages[0..2]` stays immutable for KV cache reuse.
    pub fn render_observation_prefix(&self, step: u32, reflect_due: bool) -> String {
        if self.note.is_empty() && self.facts.is_empty() && self.ledger.is_empty() && !reflect_due {
            return String::new();
        }
        let mut out = String::from("<working_memory>\n");
        if !self.note.is_empty() {
            out.push_str("notes: ");
            out.push_str(&self.note);
            out.push('\n');
        }
        if !self.facts.is_empty() {
            out.push_str("facts:\n");
            for f in &self.facts {
                out.push_str("- ");
                out.push_str(f);
                out.push('\n');
            }
        }
        if !self.ledger.is_empty() {
            out.push_str("recent_steps:\n");
            for l in &self.ledger {
                out.push_str("- ");
                out.push_str(l);
                out.push('\n');
            }
        }
        if reflect_due {
            out.push_str(&format!(
                "[Checkpoint — step {step}]: Verify actual screen/shell progress against the user's goal, update `memory`, and change approach if repeating or blocked.\n"
            ));
        }
        out.push_str("</working_memory>\n");
        out
    }
}

fn one_line(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clamp_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut end = 0usize;
    for (count, (idx, _)) in s.char_indices().enumerate() {
        if count == max_chars.saturating_sub(1) {
            end = idx;
            break;
        }
        end = s.len();
    }
    format!("{}…", &s[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_on_first_step_adds_zero_tokens() {
        let mem = WorkingMemory::new(5);
        assert!(!mem.should_reflect(1, false));
        assert!(!mem.should_reflect(1, true));
        assert_eq!(mem.render_observation_prefix(1, false), "");
    }

    #[test]
    fn retains_notes_facts_and_bounded_ledger() {
        let mut mem = WorkingMemory::new(5);
        mem.update_note("total = 42; next click Save");
        mem.record_fact("stdout: 42");
        mem.record_fact("stdout: 42"); // duplicate skipped
        for i in 1..=20 {
            mem.record_step(i, &format!("action {i}"));
        }
        let rendered = mem.render_observation_prefix(20, false);
        assert!(rendered.contains("notes: total = 42; next click Save"));
        assert_eq!(rendered.matches("- stdout: 42").count(), 1);
        assert!(!rendered.contains("step 4:"));
        assert!(rendered.contains("step 5: action 5"));
        assert!(rendered.contains("step 20: action 20"));
    }

    #[test]
    fn triggers_reflection_on_interval_and_when_stuck() {
        let mut mem = WorkingMemory::new(5);
        assert!(!mem.should_reflect(5, false));
        assert!(mem.should_reflect(6, false));
        assert!(mem.should_reflect(3, true));
        mem.mark_reflected(6);
        assert!(!mem.should_reflect(10, false));
        assert!(mem.should_reflect(11, false));
        let rendered = mem.render_observation_prefix(11, true);
        assert!(rendered.contains("[Checkpoint — step 11]"));
    }
}
