//! Stop sequences, found in text that comes in pieces.

/// Text goes in as it comes and out once no stop sequence can begin in it.
pub struct StopWatch {
    sequences: Vec<String>,
    held: String,
}

impl StopWatch {
    pub fn new(sequences: Vec<String>) -> StopWatch {
        StopWatch { sequences, held: String::new() }
    }

    /// The text that is safe to send, and whether a sequence was met: then it
    /// is the text before the sequence, and nothing after it counts.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        self.held.push_str(text);
        let met = self.sequences.iter().filter_map(|sequence| self.held.find(sequence.as_str())).min();
        if let Some(at) = met {
            let mut held = std::mem::take(&mut self.held);
            held.truncate(at);
            return (held, true);
        }
        let keep = self.sequences.iter().map(|sequence| overlap(&self.held, sequence)).max().unwrap_or(0);
        let held = self.held.split_off(self.held.len() - keep);
        (std::mem::replace(&mut self.held, held), false)
    }

    /// What was held, when the answer ends without a sequence.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

/// The length of the longest end of `text` that begins `sequence`.
fn overlap(text: &str, sequence: &str) -> usize {
    sequence
        .char_indices()
        .map(|(at, _)| at)
        .skip(1)
        .filter(|length| text.ends_with(&sequence[..*length]))
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(sequences: &[&str], pieces: &[&str]) -> (String, bool) {
        let mut watch = StopWatch::new(sequences.iter().map(|s| (*s).to_owned()).collect());
        let mut sent = String::new();
        for piece in pieces {
            let (text, met) = watch.push(piece);
            sent.push_str(&text);
            if met {
                return (sent, true);
            }
        }
        (sent + &watch.finish(), false)
    }

    #[test]
    fn a_sequence_cut_between_pieces_is_met_and_never_sent() {
        assert_eq!(run(&["КОНЕЦ"], &["да КО", "НЕ", "Ц нет"]), ("да ".to_owned(), true));
        assert_eq!(run(&["\n\n", "b"], &["a\n", "\nb"]), ("a".to_owned(), true));
    }

    #[test]
    fn a_beginning_that_comes_to_nothing_is_sent() {
        assert_eq!(run(&["КОНЕЦ"], &["КОН", "ь"]), ("КОНь".to_owned(), false));
        assert_eq!(run(&["ab"], &["xa"]), ("xa".to_owned(), false));
        assert_eq!(run(&[], &["a", "b"]), ("ab".to_owned(), false));
    }

    #[test]
    fn text_that_cannot_begin_a_sequence_is_not_held() {
        let mut watch = StopWatch::new(vec!["###".to_owned()]);
        assert_eq!(watch.push("abc"), ("abc".to_owned(), false));
        assert_eq!(watch.push("d#"), ("d".to_owned(), false));
        assert_eq!(watch.push("e"), ("#e".to_owned(), false));
    }
}
