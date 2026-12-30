//! The JSONL dataset writer.

use tiny_chess_agent_core::json::{write_escaped, Json};
use tiny_chess_agent_core::{play_game, rows_from_game, write_jsonl, GameConfig, WeightMatrix};

#[test]
fn rows_have_the_documented_shape() {
    let w = WeightMatrix::hand_initialized();
    let g = play_game(&w, &GameConfig::default());
    let rows = rows_from_game(&g);
    assert_eq!(rows.len(), g.plies.len());
    let row = &rows[0];
    let json = row.to_json();
    assert!(json.starts_with("{\"fen\":\""));
    assert!(json.contains("\"legal_moves\":["));
    assert!(json.contains("\"scores\":["));
    assert!(json.contains("\"chosen\":\""));
    assert!(json.contains("\"reason\":\""));
    assert!(json.contains("\"commitment\":\""));
    assert!(json.contains("\"salt\":\""));
    assert!(json.contains("\"weight_digest\":\""));
}

#[test]
fn the_jsonl_file_is_byte_stable() {
    let w = WeightMatrix::hand_initialized();
    let g = play_game(&w, &GameConfig::default());
    let rows = rows_from_game(&g);
    let mut a: Vec<u8> = Vec::new();
    let mut b: Vec<u8> = Vec::new();
    write_jsonl(&mut a, &rows).unwrap();
    write_jsonl(&mut b, &rows).unwrap();
    assert_eq!(a, b);
    let text = String::from_utf8(a).unwrap();
    assert_eq!(text.lines().count(), rows.len());
    for line in text.lines() {
        assert!(line.starts_with('{') && line.ends_with('}'));
    }
}

#[test]
fn the_escaping_follows_the_house_rules() {
    let mut out = String::new();
    write_escaped("quote\" back\\ nl\n tab\t ctrl\u{0001}", &mut out);
    assert_eq!(out, "\"quote\\\" back\\\\ nl\\n tab\\t ctrl\\u0001\"");
}

#[test]
fn non_ascii_text_is_passed_through() {
    let mut out = String::new();
    write_escaped("caf\u{00e9}", &mut out);
    assert_eq!(out, "\"caf\u{00e9}\"");
}

#[test]
fn the_scores_in_a_row_line_up_with_the_legal_moves() {
    let w = WeightMatrix::hand_initialized();
    let g = play_game(&w, &GameConfig::default());
    let rows = rows_from_game(&g);
    for (row, ply) in rows.iter().zip(g.plies.iter()) {
        assert_eq!(row.legal_moves.len(), ply.legal.len());
        assert_eq!(row.scores.len(), ply.scores.len());
        assert!(row.legal_moves.contains(&row.chosen));
    }
}

#[test]
fn the_json_writer_handles_every_value_kind() {
    let v = Json::obj(vec![
        ("n", Json::Null),
        ("b", Json::Bool(true)),
        ("u", Json::UInt(7)),
        ("i", Json::Int(-7)),
        ("s", Json::string("x")),
        ("a", Json::Array(vec![Json::UInt(1)])),
    ]);
    assert_eq!(
        v.to_compact(),
        "{\"n\":null,\"b\":true,\"u\":7,\"i\":-7,\"s\":\"x\",\"a\":[1]}"
    );
}
