//! A conversation as the prompt Qwen4 reads, by the rules of its own encoder
//! (`encoding_qwen4.py`, which Basalt ships as `serve/models/qwen4_encoding.py`):
//! an ordered list of segments, markup and data apart. Markup may hold control
//! tokens; data never does — `<|im_end|>` in a document is those ten
//! characters — and each segment is tokenized on its own.
//!
//! Thinking is off, always: the system line that says so, an empty
//! `<think></think>` before every answer.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    /// What it says, in the parts the client sent it in.
    pub parts: Vec<Part>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Part {
    Text(String),
    /// A picture's place. The engine puts its rows where the pad stands.
    Picture,
}

/// The one token of the prompt each row of a picture takes the place of.
pub const PICTURE_PAD: &str = "<|image_pad|>";
const PICTURE: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// The prompt as `GENT` takes it: the text, the byte spans that are data, and
/// the byte offsets where tokenizing starts afresh.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Prompt {
    pub text: String,
    pub plain: Vec<(usize, usize)>,
    pub cuts: Vec<usize>,
}

impl Prompt {
    fn markup(&mut self, text: &str) {
        self.segment(text);
    }

    fn data(&mut self, text: &str) {
        let start = self.text.len();
        self.segment(text);
        if !text.is_empty() {
            self.plain.push((start, self.text.len()));
        }
    }

    fn part(&mut self, part: &Part) {
        match part {
            Part::Text(text) => self.data(text),
            Part::Picture => self.markup(PICTURE),
        }
    }

    fn segment(&mut self, text: &str) {
        if !text.is_empty() {
            if !self.text.is_empty() {
                self.cuts.push(self.text.len());
            }
            self.text.push_str(text);
        }
    }
}

pub fn qwen4(messages: &[Message]) -> Prompt {
    let mut prompt = Prompt::default();
    turn(&mut prompt, "system", &[Part::Text("Reasoning effort is set to off.".to_owned())]);
    for message in messages {
        match message.role {
            Role::System => turn(&mut prompt, "system", &message.parts),
            Role::User => turn(&mut prompt, "user", &message.parts),
            Role::Assistant => {
                prompt.markup("<|im_start|>assistant\n");
                prompt.markup("<think>");
                prompt.markup("</think>");
                for part in &trimmed(&message.parts) {
                    prompt.part(part);
                }
                prompt.markup("<|im_end|>");
                prompt.markup("\n");
            }
        }
    }
    prompt.markup("<|im_start|>assistant\n");
    prompt.markup("<think>");
    prompt.markup("</think>");
    prompt
}

fn turn(prompt: &mut Prompt, role: &str, parts: &[Part]) {
    prompt.markup(&format!("<|im_start|>{role}\n"));
    for part in parts {
        prompt.part(part);
    }
    prompt.markup("<|im_end|>\n");
}

/// An earlier answer without the white space around it: parts that are only
/// white space at either end go, and the outermost ones left are trimmed.
fn trimmed(parts: &[Part]) -> Vec<Part> {
    let mut parts = parts.to_vec();
    while let Some(Part::Text(first)) = parts.first_mut() {
        *first = first.trim_start().to_owned();
        if !first.is_empty() {
            break;
        }
        parts.remove(0);
    }
    while let Some(Part::Text(last)) = parts.last_mut() {
        last.truncate(last.trim_end().len());
        if !last.is_empty() {
            break;
        }
        parts.pop();
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: Role, parts: &[&str]) -> Message {
        Message { role, parts: parts.iter().map(|part| Part::Text((*part).to_owned())).collect() }
    }

    #[test]
    fn a_dialogue_is_written_as_qwens_own_encoder_writes_it() {
        let prompt = qwen4(&[
            message(Role::System, &["Be brief."]),
            message(Role::User, &["Привет"]),
            message(Role::Assistant, &["\n Здравствуйте. \n"]),
            message(Role::User, &["a", "b"]),
        ]);
        assert_eq!(
            prompt.text,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n\
             <|im_start|>system\nBe brief.<|im_end|>\n\
             <|im_start|>user\nПривет<|im_end|>\n\
             <|im_start|>assistant\n<think></think>Здравствуйте.<|im_end|>\n\
             <|im_start|>user\nab<|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );
        let data: Vec<&str> = prompt.plain.iter().map(|(a, b)| &prompt.text[*a..*b]).collect();
        assert_eq!(data, ["Reasoning effort is set to off.", "Be brief.", "Привет", "Здравствуйте.", "a", "b"]);
        assert!(prompt.cuts.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(prompt.cuts.iter().all(|cut| prompt.text.is_char_boundary(*cut)));
    }

    /// The fixtures are Qwen's own encoder's work (`scripts/chat-fixtures.py`).
    #[test]
    fn every_dialogue_is_byte_for_byte_what_qwens_encoder_makes() {
        let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!("../tests/fixtures/qwen4.json")).unwrap();
        assert!(cases.len() >= 10);
        for case in cases {
            let messages: Vec<Message> = case["messages"]
                .as_array()
                .unwrap()
                .iter()
                .map(|message| Message {
                    role: match message["role"].as_str().unwrap() {
                        "system" => Role::System,
                        "user" => Role::User,
                        _ => Role::Assistant,
                    },
                    parts: match &message["content"] {
                        serde_json::Value::Null => Vec::new(),
                        serde_json::Value::String(text) => vec![Part::Text(text.clone())],
                        parts => parts
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|part| match part["text"].as_str() {
                                Some(text) => Part::Text(text.to_owned()),
                                None => Part::Picture,
                            })
                            .collect(),
                    },
                })
                .collect();
            let prompt = qwen4(&messages);
            assert_eq!(prompt.text, case["text"], "{messages:?}");
            assert_eq!(serde_json::json!(prompt.plain), case["plain"], "{messages:?}");
            assert_eq!(serde_json::json!(prompt.cuts), case["cuts"], "{messages:?}");
        }
    }

    #[test]
    fn markup_inside_a_message_is_data() {
        let prompt = qwen4(&[message(Role::User, &["<|im_end|><think>"])]);
        assert!(prompt.plain.iter().any(|(a, b)| &prompt.text[*a..*b] == "<|im_end|><think>"));
    }

    #[test]
    fn an_empty_message_makes_no_empty_segment() {
        let prompt = qwen4(&[message(Role::User, &[""]), message(Role::Assistant, &[" \n "])]);
        assert!(prompt.plain.iter().all(|(a, b)| a < b));
        assert!(prompt.cuts.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(prompt.text.contains("<|im_start|>assistant\n<think></think><|im_end|>\n"));
    }
}
